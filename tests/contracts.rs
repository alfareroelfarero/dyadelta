use dyadelta::{Config, Error, Model};

fn rows(d:usize,n:usize,mut seed:u64)->Vec<Vec<f32>>{
    (0..n).map(|_|{
        let mut v:Vec<f64>=(0..d).map(|_|{
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed>>32) as f64)/(u32::MAX as f64)*2.0-1.0
        }).collect();
        let n=v.iter().map(|a|a*a).sum::<f64>().sqrt();
        v.iter_mut().for_each(|a|*a/=n);v.iter().map(|&a|a as f32).collect()
    }).collect()
}
#[test]
fn contracts_across_dimensions_and_seeds(){
    for d in [8,16,128,384,512,768,1024]{
        for b in [2,4]{
            let c=Config::new(d,b).unwrap();
            for seed in [1,7,42]{
                let x=rows(d,20,seed);let refs:Vec<_>=x.iter().map(Vec::as_slice).collect();
                let m=Model::fit(c,&refs,seed).unwrap();
                assert_eq!(m.to_bytes(),Model::fit(c,&refs,seed).unwrap().to_bytes());
                let restored=Model::from_bytes(&m.to_bytes()).unwrap();
                assert_eq!(restored.to_bytes(),m.to_bytes());
                let p=restored.prepare_query(&x[0]).unwrap();
                for v in &x{
                    let z=restored.encode(v).unwrap();assert_eq!(z.len(),d*b/8+1);
                    assert_eq!(m.encode(v).unwrap(),z);
                    let y=restored.reconstruct(&z).unwrap();
                    let n=y.iter().map(|&a|f64::from(a).powi(2)).sum::<f64>();
                    assert!((n-1.0).abs()<2e-6);
                    let expect=x[0].iter().zip(y).map(|(&a,b)|f64::from(a)*f64::from(b)).sum::<f64>();
                    assert!((p.score(&z).unwrap()-expect).abs()<2e-6);
                }
            }
        }
    }
}
#[test]
fn validation_and_corruption(){
    assert_eq!(Config::new(7,2),Err(Error::Dimension));
    assert_eq!(Config::new(8,3),Err(Error::BitDepth));
    let c=Config::new(8,4).unwrap();let x=rows(8,8,7);
    let refs:Vec<_>=x.iter().map(Vec::as_slice).collect();let m=Model::fit(c,&refs,7).unwrap();
    assert!(matches!(m.encode(&[0.0;8]),Err(Error::NotUnit)));
    assert!(matches!(m.encode(&[f32::NAN;8]),Err(Error::NonFinite)));
    assert!(matches!(m.prepare_query(&[f32::INFINITY;8]),Err(Error::NonFinite)));
    assert!(matches!(Model::fit(c,&refs[..3],7),Err(Error::FitSize)));
    let blob=m.to_bytes();
    for n in 0..blob.len(){assert!(Model::from_bytes(&blob[..n]).is_err());}
    let mut z=m.encode(&x[0]).unwrap();z[3]|=0x80;
    assert_eq!(m.reconstruct(&z),Err(Error::Code));
    let mut bad=blob.clone();bad[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(Model::from_bytes(&bad),Err(Error::NonFinite)));
    // Mutations may still be valid models, but must never panic.
    for i in 0..blob.len(){let mut b=blob.clone();b[i]^=0xff;
        if let Ok(q)=Model::from_bytes(&b){let _=q.encode(&x[0]);}
    }
}
#[test]
fn near_poles_and_duplicate_anchors(){
    let c=Config::new(8,2).unwrap();
    let mut x=vec![vec![1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0];8];
    x[1][1]=1e-8;x[2][0]=-1.0;
    let refs:Vec<_>=x.iter().map(Vec::as_slice).collect();
    let m=Model::fit(c,&refs,1).unwrap();
    for v in &x{let z=m.encode(v).unwrap();let p=m.prepare_query(v).unwrap();
        assert!(p.score(&z).unwrap()>0.99);}
}
#[test]
fn shared_model_concurrent_queries(){
    let x=rows(64,8,1);let refs:Vec<_>=x.iter().map(Vec::as_slice).collect();
    let m=Model::fit(Config::new(64,2).unwrap(),&refs,1).unwrap();let z=m.encode(&x[0]).unwrap();
    let expected=m.prepare_query(&x[0]).unwrap().score(&z).unwrap();
    std::thread::scope(|s|{for _ in 0..8{let m=&m;let z=&z;let q=&x[0];
        s.spawn(move||assert_eq!(m.prepare_query(q).unwrap().score(z).unwrap(),expected));}});
}
