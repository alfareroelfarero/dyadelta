use dyadelta::{Config, Model};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows: Vec<Vec<f32>> = (0..8)
        .map(|i| (0..8).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let training: Vec<_> = rows.iter().map(Vec::as_slice).collect();

    let model = Model::fit(Config::new(8, 2)?, &training, 1)?;
    let model = Model::from_bytes(&model.to_bytes())?;
    let code = model.encode(&rows[0])?;
    let score = model.prepare_query(&rows[0])?.score(&code)?;

    println!("{} bytes, score {}", code.len(), score);
    Ok(())
}
