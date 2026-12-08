use dyadelta::{Config,Model};
fn main()->Result<(),Box<dyn std::error::Error>>{
    let rows:Vec<Vec<f32>>=(0..8).map(|i|(0..8).map(|j|if i==j{1.0}else{0.0}).collect()).collect();
    let refs:Vec<_>=rows.iter().map(Vec::as_slice).collect();
    let m=Model::fit(Config::new(8,2)?,&refs,1)?;
    let m=Model::from_bytes(&m.to_bytes())?;
    let code=m.encode(&rows[0])?;
    println!("{} bytes, score {}",code.len(),m.prepare_query(&rows[0])?.score(&code)?);
    Ok(())
}
