//! kouun-rs CLI: 孤雲LLM 純 Rust 推論ランタイム。
//!
//! 例:
//!   kouun-rs --model model_q4_0.goun --prompt "日本の首都はどこですか？" --max-new 64
//!   kouun-rs --model model_q4_0.goun --temp 0 --prompt "こんにちは" --stats
//!   kouun-rs --model model_f32.goun --bench --bench-new 64 --bench-repeats 3 --bench-json out.json
//!   kouun-rs --model model_f32.goun --info

use kouun_rs::engine::{format_prompt, generate, peak_rss_kb, resolve_mode, stopped_stop_strings, GenConfig};
use kouun_rs::format::GounFile;
use kouun_rs::model::{Cache, ForwardOpts, LmHeadStats, Model};
use kouun_rs::tokenizer::Tokenizer;
use serde_json::json;
use std::io::Write;
use std::time::Instant;

const HELP: &str = r#"kouun-rs — 孤雲LLM 純 Rust 推論ランタイム (.goun mmap / f32・f16・q8_0・q4_0)

使い方:
  kouun-rs --model <path.goun> [OPTIONS]

主なオプション:
  --info                     モデル構成・量子化・トークナイザ情報を表示して終了
  --prompt <TEXT>            1 回だけ生成して終了 (未指定なら対話 REPL)
  --mode auto|qa_ja|qa_en|raw  プロンプト形式 (既定 auto: 日本語・韓国語→qa_ja, 他→qa_en)
  --no-stop                  qa モードの停止文字列 (## 指示 / ## 回答 等) を無効化
  --temp <f32>               temperature (0 で greedy, 既定 0.6)
  --top-p <f32>              top_p (既定 0.9)
  --top-k <usize>            top_k (0 で無効, 既定 40)
  --rep <f32>                repetition penalty (1.0 で無効, 既定 1.15)
  --max-new <usize>          最大生成トークン数 (既定 128)
  --seed <u64>               サンプリング乱数シード
  --early-exit-margin <f32>  Margin-Driven Early Exit の閾値 (top1-top2, 0 で無効)
  --prompt-lookup            Prompt Lookup Drafting (n-gram 下書き, greedy 時) を有効化
  --prompt-lookup-max <n>    下書き最大トークン数 (既定 8)
  --no-two-stage             2 段クラスタ lm_head 枝刈り (greedy 短絡) を無効化
  --no-stream                逐次表示せず最後にまとめて出力
  --stats                    生成統計を stderr に表示
  --ids-out <path>           生成 ID・テキスト・統計を JSON 保存
  --dump-logits <path>       プロンプトの logits を JSON 書き出し (検証用)
  --dump-all-logits          --dump-logits で全位置を出力 (省略時は最終位置のみ)
  --bench                    ベンチモード (JSON 出力)
  --bench-new <n>            ベンチで生成するトークン数 (既定 64)
  --bench-repeats <r>        ベンチ反復数 (既定 3)
  --bench-json <path>        ベンチ結果 JSON の保存先
  --version                  バージョン表示

対話モードのコマンド: /temp /top_p /topk /rep /max /seed /mode /reset /help /quit
"#;

struct Args {
    model: Option<String>,
    info: bool,
    prompt: Option<String>,
    mode: String,
    no_stop: bool,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rep: f32,
    max_new: usize,
    seed: Option<u64>,
    early_exit_margin: f32,
    prompt_lookup: bool,
    prompt_lookup_max: usize,
    two_stage: bool,
    no_stream: bool,
    stats: bool,
    ids_out: Option<String>,
    dump_logits: Option<String>,
    dump_all_logits: bool,
    bench: bool,
    bench_new: usize,
    bench_repeats: usize,
    bench_json: Option<String>,
    encode: Option<String>,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            model: None,
            info: false,
            prompt: None,
            mode: "auto".to_string(),
            no_stop: false,
            temp: 0.6,
            top_p: 0.9,
            top_k: 40,
            rep: 1.15,
            max_new: 128,
            seed: None,
            early_exit_margin: 0.0,
            prompt_lookup: false,
            prompt_lookup_max: 8,
            two_stage: true,
            no_stream: false,
            stats: false,
            ids_out: None,
            dump_logits: None,
            dump_all_logits: false,
            bench: false,
            bench_new: 64,
            bench_repeats: 3,
            bench_json: None,
            encode: None,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args::default();
    let mut i = 0usize;
    let next = |i: &mut usize, name: &str| -> Result<String, String> {
        *i += 1;
        if *i >= argv.len() {
            Err(format!("option {} requires a value", name))
        } else {
            Ok(argv[*i].clone())
        }
    };
    while i < argv.len() {
        let arg = argv[i].as_str();
        match arg {
            "-h" | "--help" => {
                print!("{}", HELP);
                std::process::exit(0);
            }
            "--version" => {
                println!("kouun-rs {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--model" | "-m" => a.model = Some(next(&mut i, arg)?),
            "--info" => a.info = true,
            "--prompt" | "-p" => a.prompt = Some(next(&mut i, arg)?),
            "--mode" => a.mode = next(&mut i, arg)?,
            "--no-stop" => a.no_stop = true,
            "--temp" | "--temperature" => {
                a.temp = next(&mut i, arg)?.parse().map_err(|_| "bad --temp value".to_string())?
            }
            "--top-p" => a.top_p = next(&mut i, arg)?.parse().map_err(|_| "bad --top-p value".to_string())?,
            "--top-k" => a.top_k = next(&mut i, arg)?.parse().map_err(|_| "bad --top-k value".to_string())?,
            "--rep" | "--repetition-penalty" => {
                a.rep = next(&mut i, arg)?.parse().map_err(|_| "bad --rep value".to_string())?
            }
            "--max-new" | "--max-new-tokens" => {
                a.max_new = next(&mut i, arg)?.parse().map_err(|_| "bad --max-new value".to_string())?
            }
            "--seed" => a.seed = Some(next(&mut i, arg)?.parse().map_err(|_| "bad --seed value".to_string())?),
            "--early-exit-margin" => {
                a.early_exit_margin = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "bad --early-exit-margin value".to_string())?
            }
            "--prompt-lookup" => a.prompt_lookup = true,
            "--prompt-lookup-max" => {
                a.prompt_lookup_max = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "bad --prompt-lookup-max value".to_string())?
            }
            "--no-two-stage" => a.two_stage = false,
            "--no-stream" => a.no_stream = true,
            "--stats" => a.stats = true,
            "--ids-out" => a.ids_out = Some(next(&mut i, arg)?),
            "--dump-logits" => a.dump_logits = Some(next(&mut i, arg)?),
            "--dump-all-logits" => a.dump_all_logits = true,
            "--bench" => a.bench = true,
            "--bench-new" => a.bench_new = next(&mut i, arg)?.parse().map_err(|_| "bad --bench-new".to_string())?,
            "--bench-repeats" => {
                a.bench_repeats = next(&mut i, arg)?.parse().map_err(|_| "bad --bench-repeats".to_string())?
            }
            "--bench-json" => a.bench_json = Some(next(&mut i, arg)?),
            "--encode" => a.encode = Some(next(&mut i, arg)?),
            other => return Err(format!("unknown option: {} (--help for usage)", other)),
        }
        i += 1;
    }
    Ok(a)
}

fn build_stops(args: &Args, mode: &str) -> Vec<String> {
    if args.no_stop || mode == "raw" || mode == "none" {
        Vec::new()
    } else {
        stopped_stop_strings()
    }
}

fn gen_config(args: &Args, mode: &str, max_new: usize, temperature: f32, rep: f32) -> GenConfig {
    GenConfig {
        max_new,
        temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        rep_pen: rep,
        seed: args.seed,
        early_exit_margin: args.early_exit_margin,
        two_stage: args.two_stage,
        prompt_lookup: args.prompt_lookup,
        prompt_lookup_max: args.prompt_lookup_max,
        prompt_lookup_min_ngram: 2,
        stop_strings: build_stops(args, mode),
    }
}

fn prompt_ids_with_bos(model: &Model, tok: &Tokenizer, text: &str, mode: &str) -> (Vec<u32>, String) {
    let resolved = resolve_mode(mode, text);
    let formatted = format_prompt(text, &resolved);
    let mut ids = vec![model.cfg.bos_id];
    ids.extend(tok.encode(&formatted));
    (ids, resolved)
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(2);
        }
    };
    let model_path = match args.model.clone() {
        Some(p) => p,
        None => {
            eprintln!("error: --model <path.goun> is required (--help for usage)");
            std::process::exit(2);
        }
    };

    // ---- 読み込み (mmap + メタデータ) ----
    let t_load = Instant::now();
    let file = match GounFile::open(&model_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    };
    let model = match Model::load(&file) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    if args.info {
        println!("{}", model.info_string());
        println!("  load_time_ms={:.2}  peak_rss_kb={:?}", load_ms, peak_rss_kb());
        return;
    }

    let tok = match model.tok.as_ref() {
        Some(t) => t,
        None => {
            eprintln!("error: this .goun file has no embedded tokenizer");
            std::process::exit(1);
        }
    };

    // ---- --encode (トークナイザ検証用) ----
    if let Some(text) = args.encode.clone() {
        let ids = tok.encode(&text);
        let dec = tok.decode(&ids, false);
        let obj = json!({"ids": ids, "decoded": dec});
        println!("{}", serde_json::to_string(&obj).unwrap());
        return;
    }

    // ---- --dump-logits ----
    if let Some(path) = args.dump_logits.clone() {
        let text = args.prompt.clone().unwrap_or_default();
        let (ids, _mode) = prompt_ids_with_bos(&model, tok, &text, &args.mode);
        let mut cache = Cache::new(&model.cfg);
        let fopts = ForwardOpts { early_exit_margin: 0.0, two_stage: args.two_stage };
        let (hs, _fs) = match model.forward_tokens(&mut cache, &ids, &fopts) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("error: {}", e);
                std::process::exit(1);
            }
        };
        let vocab = model.cfg.vocab_size;
        let mut lm_stats = LmHeadStats::default();
        let mut out_logits: Vec<Vec<f32>> = Vec::new();
        if args.dump_all_logits {
            for h in hs.iter() {
                let mut l = vec![0f32; vocab];
                model.lm_head_logits(h, &mut l, &mut lm_stats);
                out_logits.push(l);
            }
        } else {
            let mut l = vec![0f32; vocab];
            model.lm_head_logits(hs.last().unwrap(), &mut l, &mut lm_stats);
            out_logits.push(l);
        }
        let obj = json!({
            "model": model_path,
            "quant": model.file_quant,
            "prompt_ids": ids,
            "logits": out_logits,
            "all_positions": args.dump_all_logits,
        });
        let s = serde_json::to_string(&obj).unwrap();
        if let Err(e) = std::fs::write(&path, s) {
            eprintln!("error writing {}: {}", path, e);
            std::process::exit(1);
        }
        return;
    }

    // ---- --bench ----
    if args.bench {
        let prompt_text = args.prompt.clone().unwrap_or_else(|| "こんにちは。".to_string());
        let (ids, resolved) = prompt_ids_with_bos(&model, tok, &prompt_text, &args.mode);
        // ベンチは既定 greedy / rep 1.0 (フラグで上書き可)
        let temp = args.temp.min(0.0).max(0.0); // 0.0 = greedy
        let rep = if args.rep == 1.15 { 1.0 } else { args.rep };
        let gcfg = gen_config(&args, &resolved, args.bench_new, temp, rep);
        let mut runs = Vec::new();
        let mut first_ids: Vec<u32> = Vec::new();
        let mut first_text = String::new();
        let mut first_forwards = 0usize;
        let mut first_draft_prop = 0usize;
        let mut first_draft_acc = 0usize;
        let mut first_early = 0usize;
        let mut first_lm = 0u64;
        let mut first_layers = 0u64;
        for r in 0..args.bench_repeats.max(1) {
            let t_all = Instant::now();
            let res = match generate(&model, tok, &ids, &gcfg, None) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("error: {}", e);
                    std::process::exit(1);
                }
            };
            let wall_ms = t_all.elapsed().as_secs_f64() * 1000.0;
            let gen_n = res.generated_ids.len().max(1) as f64;
            let ms_per_tok = res.stats.decode_ms / gen_n;
            let tok_per_s = if res.stats.decode_ms > 0.0 { 1000.0 * gen_n / res.stats.decode_ms } else { 0.0 };
            if r == 0 {
                first_ids = res.generated_ids.clone();
                first_text = res.text.clone();
                first_forwards = res.stats.forwards;
                first_draft_prop = res.stats.draft_proposed;
                first_draft_acc = res.stats.draft_accepted;
                first_early = res.stats.early_exits;
                first_lm = res.stats.lm_head_evals;
                first_layers = res.stats.layers_executed;
            }
            runs.push(json!({
                "wall_ms": wall_ms,
                "prefill_ms": res.stats.prefill_ms,
                "decode_ms": res.stats.decode_ms,
                "generated_tokens": res.generated_ids.len(),
                "ms_per_token": ms_per_tok,
                "tok_per_s": tok_per_s,
                "forwards": res.stats.forwards,
                "draft_proposed": res.stats.draft_proposed,
                "draft_accepted": res.stats.draft_accepted,
                "early_exits": res.stats.early_exits,
                "lm_head_evals": res.stats.lm_head_evals,
            }));
        }
        // 中央値
        let mut tps: Vec<f64> = runs.iter().map(|r| r["tok_per_s"].as_f64().unwrap()).collect();
        tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_tps = tps[tps.len() / 2];
        let mut mpt: Vec<f64> = runs.iter().map(|r| r["ms_per_token"].as_f64().unwrap()).collect();
        mpt.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_ms = mpt[mpt.len() / 2];
        let obj = json!({
            "model": model_path,
            "quant": model.file_quant,
            "file_bytes": model.file_bytes,
            "load_ms": load_ms,
            "prompt_tokens": ids.len(),
            "generated_tokens": first_ids.len(),
            "prefill_ms": runs[0]["prefill_ms"],
            "median_ms_per_token": median_ms,
            "median_tok_per_s": median_tps,
            "forwards": first_forwards,
            "draft_proposed": first_draft_prop,
            "draft_accepted": first_draft_acc,
            "early_exits": first_early,
            "layers_executed": first_layers,
            "lm_head_evals": first_lm,
            "peak_rss_kb": peak_rss_kb(),
            "generated_ids": first_ids,
            "text": first_text,
            "flags": {
                "temp": gcfg.temperature,
                "rep": gcfg.rep_pen,
                "two_stage": gcfg.two_stage,
                "early_exit_margin": gcfg.early_exit_margin,
                "prompt_lookup": gcfg.prompt_lookup,
                "prompt_lookup_max": gcfg.prompt_lookup_max,
                "max_new": gcfg.max_new,
            },
            "runs": runs,
        });
        let s = serde_json::to_string_pretty(&obj).unwrap();
        if let Some(p) = args.bench_json.as_ref() {
            if let Err(e) = std::fs::write(p, &s) {
                eprintln!("error writing {}: {}", p, e);
                std::process::exit(1);
            }
        }
        println!("{}", s);
        return;
    }

    // ---- 1 回生成 (--prompt) ----
    if let Some(text) = args.prompt.clone() {
        let (ids, resolved) = prompt_ids_with_bos(&model, tok, &text, &args.mode);
        let gcfg = gen_config(&args, &resolved, args.max_new, args.temp, args.rep);
        let stream = !args.no_stream;
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        let mut cb = |delta: &str| {
            let _ = out.write_all(delta.as_bytes());
            let _ = out.flush();
        };
        let on_text: Option<&mut dyn FnMut(&str)> = if stream { Some(&mut cb) } else { None };
        let res = match generate(&model, tok, &ids, &gcfg, on_text) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error: {}", e);
                std::process::exit(1);
            }
        };
        if !stream {
            let _ = out.write_all(res.text.as_bytes());
            let _ = out.flush();
        }
        if stream {
            let _ = writeln!(out);
        }
        if args.stats {
            let s = &res.stats;
            let n = s.generated_tokens.max(1) as f64;
            eprintln!(
                "[stats] prompt={} gen={} stop={} prefill={:.2}ms decode={:.2}ms ({:.1} tok/s) forwards={} early_exits={} draft={}/{} lm_evals={} load={:.2}ms rss={:?}KB",
                s.prompt_tokens,
                s.generated_tokens,
                res.stop_reason,
                s.prefill_ms,
                s.decode_ms,
                if s.decode_ms > 0.0 { 1000.0 * n / s.decode_ms } else { 0.0 },
                s.forwards,
                s.early_exits,
                s.draft_accepted,
                s.draft_proposed,
                s.lm_head_evals,
                load_ms,
                peak_rss_kb()
            );
        }
        if let Some(p) = args.ids_out.as_ref() {
            let obj = json!({
                "prompt_ids": ids,
                "ids": res.generated_ids,
                "text": res.text,
                "stop_reason": res.stop_reason,
                "matched_stop": res.matched_stop,
                "stats": {
                    "fwd_ms": res.stats.fwd_ms,
                    "snap_ms": res.stats.snap_ms,
                    "batch_tokens": res.stats.batch_tokens,
                    "prompt_tokens": res.stats.prompt_tokens,
                    "generated_tokens": res.stats.generated_tokens,
                    "prefill_ms": res.stats.prefill_ms,
                    "decode_ms": res.stats.decode_ms,
                    "forwards": res.stats.forwards,
                    "draft_proposed": res.stats.draft_proposed,
                    "draft_accepted": res.stats.draft_accepted,
                    "early_exits": res.stats.early_exits,
                    "lm_head_evals": res.stats.lm_head_evals,
                },
            });
            if let Err(e) = std::fs::write(p, serde_json::to_string(&obj).unwrap()) {
                eprintln!("error writing {}: {}", p, e);
                std::process::exit(1);
            }
        }
        return;
    }

    // ---- 対話 REPL ----
    run_repl(&model, tok, &args);
}

fn run_repl(model: &Model, tok: &Tokenizer, args: &Args) {
    let mut temp = args.temp;
    let mut top_p = args.top_p;
    let mut top_k = args.top_k;
    let mut rep = args.rep;
    let mut max_new = args.max_new;
    let mut seed = args.seed;
    let mut mode = args.mode.clone();
    let mut context = String::new();

    println!("kouun-rs interactive — /help for commands, /quit to exit");
    let stdin = std::io::stdin();
    loop {
        print!("\n> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let line = line.trim_end_matches(&['\r', '\n'][..]).to_string();
        if line.trim().is_empty() {
            continue;
        }
        if line.starts_with('/') {
            let parts: Vec<&str> = line.splitn(2, ' ').collect();
            let cmd = parts[0];
            let val = parts.get(1).map(|s| s.trim()).unwrap_or("");
            match cmd {
                "/quit" | "/exit" => break,
                "/help" => {
                    println!("/mode qa_ja|qa_en|raw|auto  /temp <f>  /top_p <f>  /topk <n>  /rep <f>  /max <n>  /seed <n|none>  /reset  /help  /quit");
                }
                "/mode" => {
                    if matches!(val, "qa_ja" | "qa_en" | "raw" | "auto") {
                        mode = val.to_string();
                        println!("mode = {}", mode);
                    } else {
                        println!("用法: /mode qa_ja|qa_en|raw|auto");
                    }
                }
                "/temp" => match val.parse::<f32>() {
                    Ok(v) => {
                        temp = v;
                        println!("temp = {}", temp);
                    }
                    Err(_) => println!("数値で指定してください"),
                },
                "/top_p" => match val.parse::<f32>() {
                    Ok(v) => {
                        top_p = v;
                        println!("top_p = {}", top_p);
                    }
                    Err(_) => println!("数値で指定してください"),
                },
                "/topk" => match val.parse::<usize>() {
                    Ok(v) => {
                        top_k = v;
                        println!("top_k = {}", top_k);
                    }
                    Err(_) => println!("整数で指定してください"),
                },
                "/rep" => match val.parse::<f32>() {
                    Ok(v) => {
                        rep = v;
                        println!("rep = {}", rep);
                    }
                    Err(_) => println!("数値で指定してください"),
                },
                "/max" => match val.parse::<usize>() {
                    Ok(v) => {
                        max_new = v;
                        println!("max_new = {}", max_new);
                    }
                    Err(_) => println!("整数で指定してください"),
                },
                "/seed" => {
                    if val == "none" || val.is_empty() {
                        seed = None;
                        println!("seed = none");
                    } else if let Ok(v) = val.parse::<u64>() {
                        seed = Some(v);
                        println!("seed = {}", v);
                    } else {
                        println!("整数または none で指定してください");
                    }
                }
                "/reset" => {
                    context.clear();
                    println!("context cleared");
                }
                other => println!("unknown command {} (/help)", other),
            }
            continue;
        }
        // 発話
        let resolved = resolve_mode(&mode, &line);
        let formatted = format_prompt(&line, &resolved);
        let new_context = if context.is_empty() {
            formatted.clone()
        } else {
            format!("{}\n{}", context, formatted)
        };
        let mut ids = vec![model.cfg.bos_id];
        ids.extend(tok.encode(&new_context));
        if ids.len() + 8 > model.cfg.max_seq_len {
            // 文脈が長すぎる → リセットして今回だけ
            context.clear();
            ids = vec![model.cfg.bos_id];
            ids.extend(tok.encode(&formatted));
        }
        context = new_context;
        let gcfg = GenConfig {
            max_new,
            temperature: temp,
            top_p,
            top_k,
            rep_pen: rep,
            seed,
            early_exit_margin: args.early_exit_margin,
            two_stage: args.two_stage,
            prompt_lookup: args.prompt_lookup,
            prompt_lookup_max: args.prompt_lookup_max,
            prompt_lookup_min_ngram: 2,
            stop_strings: build_stops(args, &resolved),
        };
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        let mut cb = |delta: &str| {
            let _ = out.write_all(delta.as_bytes());
            let _ = out.flush();
        };
        match generate(model, tok, &ids, &gcfg, Some(&mut cb)) {
            Ok(res) => {
                let _ = writeln!(out);
                context.push_str(&res.text);
                if args.stats {
                    let s = &res.stats;
                    let n = s.generated_tokens.max(1) as f64;
                    eprintln!(
                        "[stats] gen={} stop={} decode={:.2}ms ({:.1} tok/s)",
                        s.generated_tokens,
                        res.stop_reason,
                        s.decode_ms,
                        if s.decode_ms > 0.0 { 1000.0 * n / s.decode_ms } else { 0.0 }
                    );
                }
            }
            Err(e) => eprintln!("error: {}", e),
        }
    }
}
