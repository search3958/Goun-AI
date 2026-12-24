use kouun_rs::format::GounFile;
use kouun_rs::model::{Cache, ForwardOpts, Model};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let t: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let reps: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(100);
    let file = GounFile::open(path).unwrap();
    let model = Model::load(&file).unwrap();
    println!("kernel: {}", kouun_rs::quant::kernels().name);
    let toks: Vec<u32> = (0..t as u32).map(|i| 20 + i).collect();
    // warmup
    {
        let mut c = Cache::new(&model.cfg);
        let _ = model.forward_tokens(&mut c, &toks, &ForwardOpts::default()).unwrap();
    }
    let mut cache = Cache::new(&model.cfg);
    let start = Instant::now();
    for i in 0..reps {
        // 文脈が伸び続けないよう 512 トークンごとにリセット
        if cache.seen + t > model.cfg.max_seq_len || cache.seen > 400 {
            cache.reset(&model.cfg);
        }
        let mut c2 = Cache::new(&model.cfg);
        let _ = i;
        let _ = model.forward_tokens(&mut cache, &toks, &ForwardOpts::default()).unwrap();
    }
    let el = start.elapsed().as_secs_f64();
    println!("T={} reps={} total={:.3}ms per_call={:.4}ms per_token={:.4}ms tok/s={:.1}",
        t, reps, el*1000.0, el*1000.0/reps as f64, el*1000.0/(reps*t) as f64, (reps*t) as f64/el);
}
