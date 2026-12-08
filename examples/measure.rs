//! Synthetic microbenchmark, not a VQ-Bench result.
use dyadelta::{Config,Model};
use std::hint::black_box;
use std::time::Instant;

fn main()->Result<(),Box<dyn std::error::Error>>{
    let mut args=std::env::args().skip(1);
    let d:usize=args.next().unwrap_or_else(||"384".into()).parse()?;
    let b:usize=args.next().unwrap_or_else(||"2".into()).parse()?;
    let c=Config::new(d,b)?;
    if d>4096 {return Err("synthetic benchmark limited to 4096 dimensions".into());}
    let mut seed=42u64;
    let x:Vec<Vec<f32>>=(0..1000).map(|_|{
        let mut v:Vec<f64>=(0..d).map(|_|{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);(seed>>32) as f64/u32::MAX as f64-0.5}).collect();
        let n=v.iter().map(|a|a*a).sum::<f64>().sqrt();
        v.iter_mut().for_each(|a|*a/=n);v.iter().map(|&a|a as f32).collect()
    }).collect();
    let refs:Vec<_>=x.iter().map(Vec::as_slice).collect();
    let t=Instant::now();let m=Model::fit(c,&refs,1)?;let fit=t.elapsed().as_secs_f64();
    let t=Instant::now();let codes=x.iter().map(|v|m.encode(v)).collect::<Result<Vec<_>,_>>()?;
    let encode=t.elapsed().as_secs_f64();
    let mut durations=Vec::new();let mut checksum=0.0;
    for i in 0..1100{
        let q=&x[i%1000];let t=Instant::now();let p=m.prepare_query(q)?;
        for z in &codes[..100]{checksum+=black_box(p.score(black_box(z))?);}
        if i>=100{durations.push(t.elapsed().as_secs_f64()*1e6);}
    }
    durations.sort_by(f64::total_cmp);
    println!("dimension,bits,fit_s,encode_s,model_bytes,code_bytes,p50_us,p90_us,p99_us,checksum");
    println!("{d},{b},{fit},{encode},{},{},{},{},{},{checksum}",m.to_bytes().len(),c.code_bytes(),durations[499],durations[899],durations[989]);
    Ok(())
}
