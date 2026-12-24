//! PyTorch 参照 (Goun-AI) との一致検証を Python ドライバ経由で実行する統合テスト。
//!
//! - `tools/verify_parity.py` が合成 tiny モデル + demo モデルを f32/f16/q8_0/q4_0 に変換し、
//!   全位置 logits の一致・greedy 列の一致・tokenizer 一致・prompt lookup / two-stage /
//!   early-exit 無効時の整合性を確認する。
//! - Goun-AI リポジトリや python3+torch が無い環境ではスキップ (メッセージを出す)。

use std::path::Path;
use std::process::Command;

#[test]
fn parity_with_pytorch_reference() {
    let bin = env!("CARGO_BIN_EXE_kouun-rs");
    let manifest = env!("CARGO_MANIFEST_DIR");
    // 統合配置では kouun-rs/ の親が Goun-AI リポジトリ本体。旧サンドボックス既定にもフォールバック。
    let default_repo = match Path::new(manifest).parent() {
        Some(p) if p.join("kouun").join("model.py").exists() => p.to_string_lossy().into_owned(),
        _ => "/workspace/repos/Goun-AI".to_string(),
    };
    let repo = std::env::var("GOUN_AI_REPO").unwrap_or(default_repo);
    if !Path::new(&repo).join("kouun").join("model.py").exists() {
        eprintln!("skip parity_with_pytorch_reference: Goun-AI repo not found at {}", repo);
        return;
    }
    let probe = Command::new("python3")
        .args(["-c", "import torch, tokenizers, safetensors, numpy"])
        .status();
    match probe {
        Ok(s) if s.success() => {}
        _ => {
            eprintln!("skip parity_with_pytorch_reference: python3 + torch/tokenizers not available");
            return;
        }
    }
    let out = std::env::temp_dir().join(format!("kouun_rs_parity_report_{}.json", std::process::id()));
    let status = Command::new("python3")
        .arg(Path::new(manifest).join("tools").join("verify_parity.py"))
        .arg("--bin")
        .arg(&bin)
        .arg("--repo")
        .arg(&repo)
        .arg("--out")
        .arg(&out)
        .env("TOKENIZERS_PARALLELISM", "false")
        .status()
        .expect("failed to spawn python3 tools/verify_parity.py");
    assert!(status.success(), "PyTorch parity verification failed (see output above)");
}
