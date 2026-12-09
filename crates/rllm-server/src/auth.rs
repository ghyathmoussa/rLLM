use axum::{
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::Response,
};
use subtle::ConstantTimeEq;

use crate::server::AppState;

pub async fn auth_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    if let Some(ref api_key) = state.api_key {
        // Accept either OpenAI's `Authorization: Bearer <key>` or
        // Anthropic's `x-api-key: <key>`, so the same key works against
        // both the OpenAI-compatible and Anthropic-compatible routes.
        let bearer_token = req
            .headers()
            .get("Authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        let x_api_key = req.headers().get("x-api-key").and_then(|v| v.to_str().ok());
        let presented = bearer_token.or(x_api_key).ok_or(StatusCode::UNAUTHORIZED)?;

        if api_key.as_bytes().ct_eq(presented.as_bytes()).into() {
            Ok(next.run(req).await)
        } else {
            Err(StatusCode::UNAUTHORIZED)
        }
    } else {
        Ok(next.run(req).await)
    }
}
