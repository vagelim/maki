//! Auth state for a provider that takes either an API key or stored OAuth tokens.

use std::future::Future;
use std::sync::{Arc, Mutex};

use maki_storage::StateDir;
use maki_storage::auth::{OAuthTokens, load_tokens};
use tokio::task::spawn_blocking;
use tracing::debug;

use super::{ResolvedAuth, UNAUTHORIZED_STATUS, needs_refresh, refreshed_tokens};
use crate::AgentError;
use crate::provider::BoxFuture;

type ResolvedTokens = (ResolvedAuth, Option<OAuthTokens>);

pub(crate) struct OAuthFlow {
    pub provider: &'static str,
    pub refresh_tokens: fn(&OAuthTokens) -> BoxFuture<'_, Result<OAuthTokens, AgentError>>,
    pub build_resolved: fn(&str, &OAuthTokens) -> Result<ResolvedAuth, AgentError>,
    pub resolve: fn(&StateDir, &str) -> Result<ResolvedTokens, AgentError>,
    /// Runs when a refresh failed for good, before falling back to `resolve`.
    pub on_dead_tokens: fn(),
}

pub(crate) struct ManagedAuth {
    flow: &'static OAuthFlow,
    provider: Arc<str>,
    auth: Arc<Mutex<ResolvedAuth>>,
    /// The stored OAuth tokens `auth` was built from, `None` for an API key.
    tokens: Arc<Mutex<Option<OAuthTokens>>>,
    storage: Option<StateDir>,
}

impl ManagedAuth {
    pub fn from_storage(flow: &'static OAuthFlow) -> Result<Self, AgentError> {
        Self::from_storage_for(flow, flow.provider)
    }

    pub fn from_storage_for(flow: &'static OAuthFlow, provider: &str) -> Result<Self, AgentError> {
        let storage = StateDir::resolve()?;
        let (resolved, tokens) = (flow.resolve)(&storage, provider)?;
        Ok(Self {
            flow,
            provider: Arc::from(provider),
            auth: Arc::new(Mutex::new(resolved)),
            tokens: Arc::new(Mutex::new(tokens)),
            storage: Some(storage),
        })
    }

    pub fn externally_managed(flow: &'static OAuthFlow, auth: Arc<Mutex<ResolvedAuth>>) -> Self {
        Self::externally_managed_for(flow, flow.provider, auth)
    }

    pub fn externally_managed_for(
        flow: &'static OAuthFlow,
        provider: &str,
        auth: Arc<Mutex<ResolvedAuth>>,
    ) -> Self {
        Self {
            flow,
            provider: Arc::from(provider),
            auth,
            tokens: Arc::default(),
            storage: None,
        }
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn current(&self) -> ResolvedAuth {
        self.auth.lock().unwrap().clone()
    }

    #[cfg(test)]
    pub fn set_test_storage(&mut self, storage: StateDir) {
        self.storage = Some(storage);
    }

    pub fn storage(&self) -> Option<&StateDir> {
        self.storage.as_ref()
    }

    pub fn is_oauth(&self) -> bool {
        self.storage
            .as_ref()
            .is_some_and(|dir| load_tokens(dir, &self.provider).is_some())
    }

    /// Installs the result inside a task of its own, so a dropped caller still
    /// leaves it in use.
    async fn refresh(&self) -> Result<(), AgentError> {
        let storage = self.storage.clone().ok_or_else(|| AgentError::Config {
            message: "OAuth refresh not available for externally-managed auth".into(),
        })?;
        let rejected = self.auth.lock().unwrap().access_token().map(str::to_owned);
        let shared = Arc::clone(&self.auth);
        let held = Arc::clone(&self.tokens);
        let flow = self.flow;
        let provider = Arc::clone(&self.provider);
        tokio::spawn(async move {
            match refreshed_tokens(
                &storage,
                &provider,
                rejected.as_deref(),
                flow.refresh_tokens,
            )
            .await
            {
                Ok(fresh) => {
                    *shared.lock().unwrap() = (flow.build_resolved)(&provider, &fresh)?;
                    *held.lock().unwrap() = Some(fresh);
                    Ok(())
                }
                Err(e) if e.is_retryable() => Err(e),
                Err(e) => {
                    (flow.on_dead_tokens)();
                    if let Ok((fallback, tokens)) = (flow.resolve)(&storage, &provider) {
                        *shared.lock().unwrap() = fallback;
                        *held.lock().unwrap() = tokens;
                    }
                    Err(e)
                }
            }
        })
        .await??;
        debug!(provider = &*self.provider, "refreshed OAuth token");
        Ok(())
    }

    pub async fn refresh_if_oauth(&self) -> Result<(), AgentError> {
        if self.is_oauth() {
            self.refresh().await
        } else {
            Ok(())
        }
    }

    pub async fn refresh_if_stale(&self) -> Result<(), AgentError> {
        let Some(storage) = self
            .storage
            .as_ref()
            .filter(|dir| needs_refresh(dir, &self.provider, self.tokens.lock().unwrap().as_ref()))
        else {
            return Ok(());
        };
        match self.refresh().await {
            Err(e) if !e.is_retryable() => (self.flow.resolve)(storage, &self.provider)
                .map(drop)
                .map_err(|e| AgentError::api(UNAUTHORIZED_STATUS, e.to_string())),
            result => result,
        }
    }

    pub async fn with_retry<T, F, Fut>(&self, f: F) -> Result<T, AgentError>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<T, AgentError>>,
    {
        let result = f().await;
        if self.is_oauth() && matches!(&result, Err(e) if e.is_auth_error()) {
            match self.refresh().await {
                Ok(()) => return f().await,
                Err(e) if e.is_retryable() => return Err(e),
                Err(_) => {}
            }
        }
        result
    }

    pub async fn reload(&self) -> Result<(), AgentError> {
        let Some(storage) = self.storage.clone() else {
            return Ok(());
        };
        let resolve = self.flow.resolve;
        let provider = Arc::clone(&self.provider);
        let (resolved, tokens) = spawn_blocking(move || resolve(&storage, &provider)).await??;
        *self.auth.lock().unwrap() = resolved;
        *self.tokens.lock().unwrap() = tokens;
        debug!(provider = &*self.provider, "reloaded auth from storage");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use maki_storage::auth::save_tokens;
    use tempfile::TempDir;

    use super::*;

    const PROVIDER: &str = "managed-auth-test";
    const STORED: &str = "stored-access";
    const REFRESH_TOKEN: &str = "stored-refresh";
    const API_KEY: &str = "fallback-key";
    const ERROR_MESSAGE: &str = "refresh failed";
    const TRANSIENT_STATUS: u16 = 503;
    const FAR_FUTURE: u64 = u64::MAX;

    static TRANSIENT_HOOK_RAN: AtomicBool = AtomicBool::new(false);
    static DEAD_HOOK_RAN: AtomicBool = AtomicBool::new(false);

    const TRANSIENT_FLOW: OAuthFlow = OAuthFlow {
        provider: PROVIDER,
        refresh_tokens: |_| {
            Box::pin(async { Err(AgentError::api(TRANSIENT_STATUS, ERROR_MESSAGE)) })
        },
        build_resolved: |provider, tokens| ResolvedAuth::bearer(provider, &tokens.access),
        resolve: |_, _| Ok((ResolvedAuth::bearer(PROVIDER, API_KEY)?, None)),
        on_dead_tokens: || TRANSIENT_HOOK_RAN.store(true, Ordering::Relaxed),
    };

    const DEAD_FLOW: OAuthFlow = OAuthFlow {
        refresh_tokens: |_| {
            Box::pin(async { Err(AgentError::api(UNAUTHORIZED_STATUS, ERROR_MESSAGE)) })
        },
        on_dead_tokens: || DEAD_HOOK_RAN.store(true, Ordering::Relaxed),
        ..TRANSIENT_FLOW
    };

    fn stored_auth(flow: &'static OAuthFlow) -> (TempDir, ManagedAuth) {
        let dir = TempDir::new().expect("temp dir");
        let storage = StateDir::from_path(dir.path().to_path_buf());
        let tokens = OAuthTokens {
            access: STORED.into(),
            refresh: REFRESH_TOKEN.into(),
            expires: FAR_FUTURE,
            account_id: None,
        };
        save_tokens(&storage, PROVIDER, &tokens).expect("save tokens");
        let auth = ManagedAuth {
            flow,
            provider: Arc::from(PROVIDER),
            auth: Arc::new(Mutex::new(
                ResolvedAuth::bearer(PROVIDER, STORED).expect("auth"),
            )),
            tokens: Arc::new(Mutex::new(Some(tokens))),
            storage: Some(storage),
        };
        (dir, auth)
    }

    #[tokio::test]
    async fn profile_refresh_and_reload_use_its_own_tokens() {
        const PROFILE: &str = "managed-auth-profile";
        const RELOADED: &str = "profile-reloaded-access";
        const PROFILE_FLOW: OAuthFlow = OAuthFlow {
            resolve: |storage, provider| {
                let tokens = load_tokens(storage, provider).expect("profile tokens");
                Ok((
                    ResolvedAuth::bearer(provider, &tokens.access)?,
                    Some(tokens),
                ))
            },
            on_dead_tokens: || {},
            ..TRANSIENT_FLOW
        };
        let dir = TempDir::new().expect("temp dir");
        let storage = StateDir::from_path(dir.path().to_path_buf());
        let mut tokens = OAuthTokens {
            access: STORED.into(),
            refresh: REFRESH_TOKEN.into(),
            expires: FAR_FUTURE,
            account_id: None,
        };
        save_tokens(&storage, PROFILE, &tokens).expect("save profile tokens");
        let mut auth = ManagedAuth::externally_managed_for(
            &PROFILE_FLOW,
            PROFILE,
            Arc::new(Mutex::new(ResolvedAuth::withheld())),
        );
        auth.set_test_storage(storage.clone());
        assert!(auth.is_oauth());
        auth.refresh().await.expect("adopt profile tokens");
        assert_eq!(auth.current().access_token(), Some(STORED));
        assert_eq!(
            auth.tokens
                .lock()
                .unwrap()
                .as_ref()
                .map(|tokens| tokens.access.as_str()),
            Some(STORED),
        );
        tokens.access = RELOADED.into();
        save_tokens(&storage, PROFILE, &tokens).expect("save updated profile tokens");
        auth.reload().await.expect("reload profile tokens");
        assert_eq!(auth.current().access_token(), Some(RELOADED));
        assert!(load_tokens(&storage, PROVIDER).is_none());
    }

    #[tokio::test]
    async fn dead_tokens_run_the_hook_and_fall_back() {
        let (_dir, auth) = stored_auth(&DEAD_FLOW);
        auth.refresh().await.expect_err("refresh should fail");
        assert!(DEAD_HOOK_RAN.load(Ordering::Relaxed));
        assert_eq!(auth.current().access_token(), Some(API_KEY));
        assert!(auth.tokens.lock().unwrap().is_none());
    }

    #[tokio::test]
    async fn transient_failure_keeps_the_tokens() {
        let (_dir, auth) = stored_auth(&TRANSIENT_FLOW);
        let error = auth.refresh().await.expect_err("refresh should fail");
        assert!(error.is_retryable());
        assert!(!TRANSIENT_HOOK_RAN.load(Ordering::Relaxed));
        assert_eq!(auth.current().access_token(), Some(STORED));
        assert!(auth.tokens.lock().unwrap().is_some());
        assert!(auth.is_oauth());
    }
}
