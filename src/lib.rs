//! Standalone, dependency-free research codec for finite unit embeddings.
//! This implementation is NOT the measured VQ-Bench adapter.
#![forbid(unsafe_code)]

use std::f64::consts::PI;
use std::fmt;
const L2: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];
const L4: [f32; 16] = [
    -2.7311945, -2.067441, -1.6164382, -1.2547154, -0.9410289,
    -0.6557474, -0.38741016, -0.128177, 0.128177, 0.38741016,
    0.6557474, 0.9410289, 1.2547154, 1.6164382, 2.067441, 2.7311945,
];
const MAX_DIM: usize = 65536;
const MAX_FIT_CELLS: usize = 32_000_000;
const HEADER: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Dimension, BitDepth, FitSize, NonFinite, NotUnit, Format, Model, Code,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Dyadelta: {:?}", self)
    }
}
impl std::error::Error for Error {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    dim: usize,
    bits: usize,
}
impl Config {
    pub fn new(dim: usize, bits: usize) -> Result<Self, Error> {
        if !(8..=MAX_DIM).contains(&dim) || dim % 8 != 0 { return Err(Error::Dimension); }
        if bits != 2 && bits != 4 { return Err(Error::BitDepth); }
        Ok(Self { dim, bits })
    }
    pub fn dim(self) -> usize { self.dim }
    pub fn bits(self) -> usize { self.bits }
    pub fn code_bytes(self) -> usize { self.dim * self.bits / 8 + 1 }
    fn payload_bytes(self) -> usize { 4 * (4 * self.dim + (1 << self.bits) + 8) }
    fn levels(self) -> &'static [f32] { if self.bits == 2 { &L2 } else { &L4 } }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x*y).sum()
}
fn norm(x: &[f64]) -> f64 { dot(x,x).sqrt() }
fn unit(x: &mut [f64]) -> f64 {
    let n=norm(x); if n>0.0 { for v in x { *v/=n; } } n
}
fn checked_vector(x: &[f32], d: usize, normalized: bool) -> Result<Vec<f64>,Error> {
    if x.len()!=d { return Err(Error::Dimension); }
    if x.iter().any(|v| !v.is_finite()) { return Err(Error::NonFinite); }
    let mut y:Vec<f64>=x.iter().map(|&v| f64::from(v)).collect();
    if normalized {
        if (unit(&mut y)-1.0).abs()>1e-4 { return Err(Error::NotUnit); }
    }
    Ok(y)
}
fn reflector(c: &[f64]) -> Vec<f64> {
    let mut v=c.to_vec();
    // Stable evaluation of c[0]-1 near +e1 for a unit vector.
    v[0]=if c[0]>0.0 { -dot(&c[1..],&c[1..])/(1.0+c[0]) } else { c[0]-1.0 };
    unit(&mut v); v
}
fn reflect(x: &[f64], v: &[f64]) -> Vec<f64> {
    let k=2.0*dot(x,v);
    x.iter().zip(v).map(|(a,b)| a-k*b).collect()
}
fn group(x:&[f64], anchors:&[Vec<f64>]) -> usize {
    let mut g=0; let mut best=dot(x,&anchors[0]);
    for (i,c) in anchors.iter().enumerate().skip(1) {
        let v=dot(x,c); if v>best {g=i;best=v;}
    } g
}
fn splitmix(s:&mut u64)->u64 {
    *s=s.wrapping_add(0x9e3779b97f4a7c15);
    let mut z=*s; z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)
}
fn grid(lo:f64,hi:f64)->Vec<f64>{
    let mut g:Vec<f64>=(0..16).map(|i| PI*i as f64/15.0)
        .chain((0..240).map(|i|lo+(hi-lo)*i as f64/239.0)).collect();
    g.sort_by(f64::total_cmp);g
}
fn quantile(x:&[f64],p:f64)->f64{
    let i=p*(x.len()-1) as f64;let lo=i.floor() as usize;let hi=i.ceil() as usize;
    x[lo]+(x[hi]-x[lo])*(i-lo as f64)
}
fn target(a:f64,b:f64)->f64{
    if b>=0.0 { b.atan2(a).clamp(0.0,PI) } else if a>=0.0 {0.0} else {PI}
}
fn angle(a:f64,b:f64,g:&[f64])->usize{
    // Exhaustive endpoint comparison in the negative-beta case; otherwise the
    // objective is unimodal around target and adjacent grid points suffice.
    if b<0.0 {return if a>=0.0 {0} else {g.len()-1};}
    let hi=g.partition_point(|&v|v<target(a,b)).min(g.len()-1);
    let lo=hi.saturating_sub(1);
    let f=|i:usize|a*g[i].cos()+b*g[i].sin();
    if f(lo)>=f(hi){lo}else{hi}
}
fn components(x:&[f64],c:&[f64],h:&[f64],levels:&[f32])->(f64,f64,Vec<usize>){
    let a=dot(x,c).clamp(-1.0,1.0);let hx=reflect(x,h);
    let mut y=hx[1..].to_vec();let r=unit(&mut y);let scale=(y.len() as f64).sqrt();
    let z:Vec<usize>=y.iter().map(|u|levels.windows(2)
        .take_while(|w|u*scale >= (f64::from(w[0])+f64::from(w[1]))*0.5).count()).collect();
    let mut p=0.0;let mut s=0.0;
    for (&u,&k) in y.iter().zip(&z){let v=f64::from(levels[k]);p+=u*v;s+=v*v;}
    (a,r*p/s.sqrt(),z)
}
#[derive(Debug,Clone)]
pub struct Model {
    config:Config, anchors:Vec<Vec<f64>>, reflectors:Vec<Vec<f64>>,
    grids:Vec<Vec<f64>>, trig:Vec<Vec<(f64,f64)>>, payload:Vec<u8>,
}
impl Model {
    /// Fit four anchors, using at most 24 Lloyd iterations. Early exit only
    /// after identical consecutive assignments. Accepts finite unit rows.
    pub fn fit(config:Config, rows:&[&[f32]], seed:u64)->Result<Self,Error>{
        if rows.len()<4 || rows.len()>MAX_FIT_CELLS/config.dim {return Err(Error::FitSize);}
        let x:Vec<Vec<f64>>=rows.iter().map(|v|checked_vector(v,config.dim,true)).collect::<Result<_,_>>()?;
        let mut rng=seed.wrapping_add(222);let mut idx=Vec::new();
        // Bound initialization even for pathological RNG/data combinations.
        for _ in 0..64 {
            let i=(splitmix(&mut rng)%(x.len() as u64)) as usize;
            if !idx.contains(&i){idx.push(i);}if idx.len()==4{break;}
        }
        for i in 0..x.len(){if idx.len()==4{break;}if !idx.contains(&i){idx.push(i);}}
        let mut c:Vec<Vec<f64>>=idx.iter().map(|&i|x[i].clone()).collect();
        let mut prior=Vec::new();
        for _ in 0..24{
            let labels:Vec<usize>=x.iter().map(|v|group(v,&c)).collect();
            if labels==prior{break;}
            let mut sums=vec![vec![0.0;config.dim];4];
            for (v,&g) in x.iter().zip(&labels){for (s,a) in sums[g].iter_mut().zip(v){*s+=a;}}
            for g in 0..4{if unit(&mut sums[g])>0.0{c[g]=sums[g].clone();}}
            prior=labels;
        }
        let mut p=Vec::with_capacity(config.payload_bytes());
        for v in &mut c{
            for a in v.iter_mut(){let f=*a as f32;p.extend_from_slice(&f.to_le_bytes());*a=f64::from(f);}
            unit(v);
        }
        let h:Vec<_>=c.iter().map(|v|reflector(v)).collect();
        let l=config.levels();
        for a in l{p.extend_from_slice(&a.to_le_bytes());}
        let mut t=vec![Vec::<f64>::new();4];
        for v in &x{let g=group(v,&c);let (a,b,_)=components(v,&c[g],&h[g],l);t[g].push(target(a,b));}
        for v in &mut t{
            v.sort_by(f64::total_cmp);
            let (lo,hi)=if v.len()>5{((quantile(v,0.005)-0.025).max(0.0),(quantile(v,0.995)+0.025).min(PI))}else{(0.0,PI)};
            p.extend_from_slice(&(lo as f32).to_le_bytes());p.extend_from_slice(&(hi as f32).to_le_bytes());
        }
        Self::from_legacy_payload(config,&p)
    }
    /// Import a trusted adapter's unit-mode, no-debias payload with validation.
    /// No legacy header or inferred dimensions. Rejects noncanonical level tables.
    pub fn from_legacy_payload(config:Config, bytes:&[u8])->Result<Self,Error>{
        if bytes.len()!=config.payload_bytes(){return Err(Error::Format);}
        let f:Vec<f32>=bytes.chunks_exact(4).map(|b|f32::from_le_bytes([b[0],b[1],b[2],b[3]])).collect();
        if f.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
        let mut anchors=Vec::new();
        for a in f[..4*config.dim].chunks_exact(config.dim){
            let mut v:Vec<f64>=a.iter().map(|&z|f64::from(z)).collect();
            if (unit(&mut v)-1.0).abs()>1e-4{return Err(Error::Model);}
            anchors.push(v);
        }
        let start=4*config.dim;let end=start+(1<<config.bits);
        if &f[start..end]!=config.levels(){return Err(Error::Model);}
        let mut grids=Vec::new();
        for b in f[end..].chunks_exact(2){
            if b[0]<0.0 || b[1]>PI as f32 || b[0]>b[1]{return Err(Error::Model);}
            grids.push(grid(f64::from(b[0]).min(PI),f64::from(b[1]).min(PI)));
        }
        let reflectors=anchors.iter().map(|v|reflector(v)).collect();
        let trig=grids.iter().map(|v|v.iter().map(|t|(t.cos(),t.sin())).collect()).collect();
        Ok(Self{config,anchors,reflectors,grids,trig,payload:bytes.to_vec()})
    }
    pub fn config(&self)->Config{self.config}
    /// Version 1 model envelope: magic, version, b, flags, reserved, dimension,
    /// payload length, payload; little endian. No untrusted unchecked decoding.
    pub fn to_bytes(&self)->Vec<u8>{
        let mut v=Vec::with_capacity(HEADER+self.payload.len());
        v.extend_from_slice(b"DYAD");v.extend_from_slice(&[1,self.config.bits as u8,1,0]);
        v.extend_from_slice(&(self.config.dim as u32).to_le_bytes());
        v.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        v.extend_from_slice(&self.payload);v
    }
    pub fn from_bytes(b:&[u8])->Result<Self,Error>{
        if b.len()<HEADER || &b[..4]!=b"DYAD" || b[4]!=1 || b[6]!=1 || b[7]!=0{return Err(Error::Format);}
        let d=u32::from_le_bytes([b[8],b[9],b[10],b[11]]) as usize;
        let size=u32::from_le_bytes([b[12],b[13],b[14],b[15]]) as usize;
        let c=Config::new(d,b[5] as usize)?;
        if size!=c.payload_bytes() || b.len()-HEADER!=size{return Err(Error::Format);}
        Self::from_legacy_payload(c,&b[HEADER..])
    }
    pub fn encode(&self,x:&[f32])->Result<Vec<u8>,Error>{
        let x=checked_vector(x,self.config.dim,true)?;let g=group(&x,&self.anchors);
        let (a,b,z)=components(&x,&self.anchors[g],&self.reflectors[g],self.config.levels());
        let bits=self.config.bits;let mut code=vec![0u8;self.config.code_bytes()];
        for (j,&k) in z.iter().enumerate(){let p=j*bits;code[p/8]|=(k as u8)<<(p%8);}
        let p=(self.config.dim-1)*bits;code[p/8]|=(g as u8)<<(p%8);
        let width=code.len()-1;code[width]=angle(a,b,&self.grids[g]) as u8;Ok(code)
    }
    fn parts(&self,code:&[u8])->Result<(usize,f64,f64),Error>{
        if code.len()!=self.config.code_bytes(){return Err(Error::Code);}
        let p=(self.config.dim-1)*self.config.bits;
        if self.config.bits==4 && code[p/8]&0xc0!=0{return Err(Error::Code);}
        let g=(usize::from(code[p/8])>>(p%8))&3;
        let (a,r)=self.trig[g][usize::from(code[code.len()-1])];Ok((g,a,r))
    }
    fn level(&self,code:&[u8],j:usize)->f64{
        let p=j*self.config.bits;let k=(usize::from(code[p/8])>>(p%8))&((1<<self.config.bits)-1);
        f64::from(self.config.levels()[k])
    }
    pub fn reconstruct(&self,code:&[u8])->Result<Vec<f32>,Error>{
        let (g,a,r)=self.parts(code)?;let mut v=Vec::with_capacity(self.config.dim);
        v.push(0.0);v.extend((0..self.config.dim-1).map(|j|self.level(code,j)));unit(&mut v);
        let h=reflect(&v,&self.reflectors[g]);
        Ok(h.iter().zip(&self.anchors[g]).map(|(u,c)|(a*c+r*u) as f32).collect())
    }
    pub fn prepare_query(&self,q:&[f32])->Result<PreparedQuery<'_>,Error>{
        let q=checked_vector(q,self.config.dim,false)?;
        let prep=self.anchors.iter().zip(&self.reflectors).map(|(c,h)|(dot(&q,c),reflect(&q,h))).collect();
        Ok(PreparedQuery{model:self,prep})
    }
}
pub struct PreparedQuery<'a>{model:&'a Model,prep:Vec<(f64,Vec<f64>)>}
impl PreparedQuery<'_>{
    /// Direct packed inner product. f64 result avoids overflow for finite f32 queries.
    pub fn score(&self,code:&[u8])->Result<f64,Error>{
        let (g,a,r)=self.model.parts(code)?;let mut p=0.0;let mut s=0.0;
        for (j,u) in self.prep[g].1[1..].iter().enumerate(){
            let v=self.model.level(code,j);p+=u*v;s+=v*v;
        }
        Ok(a*self.prep[g].0+r*p/s.sqrt())
    }
}
