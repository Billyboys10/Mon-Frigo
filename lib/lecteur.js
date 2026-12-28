// Lecteur de photos : tout se passe sur le téléphone, rien n'est envoyé.
// Repère les lignes de texte, les lit, puis cherche une date et un code-barres.
if(typeof importScripts==='function'&&typeof document==='undefined')importScripts('ort.js','zxing.js');

const SIGNES='0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~!"#$%&\'()*+,-./ ';
let reperer,lire,pret;
async function ouvrir(nom){const r=await fetch(nom);if(!r.ok)throw Error(nom);
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()}
async function charger(){
  const [w,z,a,b]=await Promise.all(['ort.wasm.gz','zxing.wasm.gz','reperer.onnx.gz','lire.onnx.gz'].map(ouvrir));
  ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
  const adr=URL.createObjectURL(new Blob([w],{type:'application/wasm'}));ort.env.wasm.wasmPaths={'ort-wasm-simd.wasm':adr};
  const o={executionProviders:['wasm']};
  reperer=await ort.InferenceSession.create(new Uint8Array(a),o);
  URL.revokeObjectURL(adr);
  lire=await ort.InferenceSession.create(new Uint8Array(b),o);
  await ZXingWASM.prepareZXingModule({overrides:{wasmBinary:z},fireImmediately:true});
}

const toile=(w,h)=>{const c=new OffscreenCanvas(w,h);return[c,c.getContext('2d',{willReadFrequently:true})]};
function tenseur(px,w,h,moy,ect){const n=w*h,t=new Float32Array(n*3);
  for(let i=0;i<n;i++)for(let k=0;k<3;k++)t[k*n+i]=(px[i*4+2-k]/255-moy[k])/ect[k];
  return new ort.Tensor('float32',t,[1,3,h,w])}

// Zones de texte : rectangles inclinés, en pixels de l'image d'origine
async function zones(img,cote){
  const e=Math.min(1,cote/Math.max(img.width,img.height)),W=Math.max(32,Math.round(img.width*e/32)*32),H=Math.max(32,Math.round(img.height*e/32)*32);
  const [,g]=toile(W,H);g.drawImage(img,0,0,W,H);
  const r=await reperer.run({[reperer.inputNames[0]]:tenseur(g.getImageData(0,0,W,H).data,W,H,[.485,.456,.406],[.229,.224,.225])});
  const p=r[reperer.outputNames[0]].data,vu=new Uint8Array(W*H),pile=new Int32Array(W*H),out=[],sx=img.width/W,sy=img.height/H;
  for(let s=0;s<p.length;s++){if(vu[s]||p[s]<.3)continue;
    let n=0,fin=1,som=0,mx=0,my=0;pile[0]=s;vu[s]=1;
    while(n<fin){const q=pile[n++],x=q%W,y=(q/W)|0;som+=p[q];mx+=x;my+=y;
      for(const v of[x>0?q-1:-1,x<W-1?q+1:-1,y>0?q-W:-1,y<H-1?q+W:-1])if(v>=0&&!vu[v]&&p[v]>=.3){vu[v]=1;pile[fin++]=v}}
    if(n<12||som/n<.5)continue;mx/=n;my/=n;
    let xx=0,yy=0,xy=0;for(let i=0;i<n;i++){const x=pile[i]%W-mx,y=((pile[i]/W)|0)-my;xx+=x*x;yy+=y*y;xy+=x*y}
    let a=.5*Math.atan2(2*xy,xx-yy);if(Math.abs(xx-yy)+Math.abs(xy)<.15*(xx+yy))a=0;
    const c=Math.cos(a),d=Math.sin(a);let u0=1e9,u1=-1e9,v0=1e9,v1=-1e9;
    for(let i=0;i<n;i++){const x=pile[i]%W-mx,y=((pile[i]/W)|0)-my,u=x*c+y*d,v=y*c-x*d;if(u<u0)u0=u;if(u>u1)u1=u;if(v<v0)v0=v;if(v>v1)v1=v}
    const l=u1-u0+1,h=v1-v0+1,m=l*h*1.6/(2*(l+h)),k=(sx+sy)/2,uc=(u0+u1)/2,vc=(v0+v1)/2;
    out.push({x:(mx+uc*c-vc*d+.5)*sx,y:(my+uc*d+vc*c+.5)*sy,l:(l+2*m)*k,h:(h+2*m)*k,a})}
  return out}

function decouper(img,z,H,flou,tour){const L=Math.max(16,Math.min(960,Math.round(z.l/z.h*H))),[c,g]=toile(L,H);
  g.fillStyle='#808080';g.fillRect(0,0,L,H);if(flou)g.filter=`blur(${flou}px)`;
  g.imageSmoothingQuality='high';g.translate(L/2,H/2);g.rotate(-z.a+(tour?Math.PI:0));const k=H/z.h;g.scale(k,k);g.drawImage(img,-z.x,-z.y);
  return[c,g,L]}
async function texte(img,z,flou,tour,doute=.02){
  const [,g,L]=decouper(img,z,48,flou,tour);
  const r=await lire.run({[lire.inputNames[0]]:tenseur(g.getImageData(0,0,L,48).data,L,48,[.5,.5,.5],[.5,.5,.5])});
  const o=r[lire.outputNames[0]],[,T,C]=o.dims,d=o.data;const c=[];let s=0,n=0,av=0;
  for(let i=0;i<T;i++){let m=0;for(let j=1;j<C;j++)if(d[i*C+j]>d[i*C+m])m=j;
    if(m&&m!==av){c.push([SIGNES[m-1]??'',i]);s+=d[i*C+m];n++}av=m}
  // le modèle oublie souvent les espaces : entre deux lettres, on regarde s'il en a hésité à mettre un
  const mot=/[a-z]/i;let t='';
  c.forEach(([x,i],k)=>{if(k&&(mot.test(x)||mot.test(c[k-1][0]))){let e=0;for(let j=c[k-1][1]+1;j<i;j++)e=Math.max(e,d[j*C+C-1]);if(e>doute)t+=' '}t+=x});
  return{t:t.replace(/\s+/g,' ').trim(),s:n?s/n:0}}

// ---- Dates ----
const MOIS={JAN:1,JANV:1,JANVIER:1,FEV:2,FEVR:2,FEVRIER:2,FEB:2,MAR:3,MARS:3,AVR:4,AVRIL:4,APR:4,MAI:5,MAY:5,JUN:6,JUIN:6,JUL:7,JUIL:7,JUILLET:7,AOU:8,AOUT:8,AUG:8,SEP:9,SEPT:9,SEPTEMBRE:9,OCT:10,OCTOBRE:10,NOV:11,NOVEMBRE:11,DEC:12,DECEMBRE:12};
const NM=Object.keys(MOIS).sort((a,b)=>b.length-a.length).map(m=>m.replace(/O/g,'[O0]').replace(/I/g,'[I1]').replace(/^J/,'[JT]')).join('|');
const BON=/JUSQU|PREFER|CONSOMM|EXPIR|PEREMPT|BEST BEF|USE BY|\bDLC\b|\bDDM\b|\bDLUO\b|\bEXP\b|\bBBE?\b|A CONS/,MAUVAIS=/FABRI|EMBALL|CONDITIONN|PRODUIT LE|ABATT|PONDU|PONTE|CONGELE LE|PACKED|PROD\b/;
const maj=s=>s.toUpperCase().replace(/Œ/g,'OE').normalize('NFD').replace(/[\u0300-\u036f]/g,'');
// « O » lu pour 0, « I » pour 1… seulement au milieu de chiffres
const chiffres=s=>s.replace(/(?<![A-Z])[0-9OQILSBZ|]*[0-9][0-9OQILSBZ|]*(?![A-Z])/g,m=>m.replace(/[OQ]/g,'0').replace(/[IL|]/g,'1').replace(/S/g,'5').replace(/B/g,'8').replace(/Z/g,'2'));
function jourDe(a,m,j){if(a<100)a+=2000;if(m<1||m>12)return'';const n=new Date(a,m,0).getDate();if(j==null)j=n;if(j<1||j>n)return'';
  return a+'-'+String(m).padStart(2,'0')+'-'+String(j).padStart(2,'0')}
function trouver(ligne,auj){
  const s=chiffres(maj(ligne)),out=[],ici=new Date(auj+'T12:00'),an=ici.getFullYear();
  const jours=d=>Math.round((new Date(d+'T12:00')-ici)/864e5);
  const pose=(d,pts,plus)=>{if(!d)return false;const n=jours(d);if(n<-400||n>3700)return false;out.push({d,pts:pts-(n<0?1:0),...plus});return true};
  // sans année : la prochaine fois que ce jour arrive (ou passé depuis moins de 2 mois)
  const devine=(m,j)=>{for(const a of[an-1,an,an+1]){const d=jourDe(a,m,j);if(d&&jours(d)>=-60)return d}return''};
  const tous=(re,f)=>{let m;re.lastIndex=0;while(m=re.exec(s)){f(m)?0:re.lastIndex=m.index+1}};
  const S='\\s*[./,\\- ]\\s*';
  tous(RegExp(`(?<!\\d)(20\\d\\d)${S}(\\d{1,2})${S}(\\d{1,2})(?!\\d)`,'g'),m=>pose(jourDe(+m[1],+m[2],+m[3]),3));
  tous(RegExp(`(?<!\\d)(\\d{1,2})${S}(\\d{1,2})${S}(20\\d\\d(?!\\d)|\\d\\d(?!\\d)|\\d\\d(?=\\d\\d[:H]\\d\\d))`,'g'),m=>pose(jourDe(+m[3],+m[2],+m[1]),3));
  tous(RegExp(`(?:(?<!\\d)(\\d{1,2})\\s*[./\\-]?\\s*)?(?<![A-Z])(${NM})(?![A-Z])\\.?\\s*[./\\-]?\\s*(20\\d\\d(?!\\d)|\\d\\d(?!\\d))?`,'g'),m=>{
    const mo=MOIS[m[2].replace(/0/g,'O').replace(/1/g,'I').replace(/^T/,'J')];if(!m[1]&&!m[3])return false;
    return m[3]?m[1]?pose(jourDe(+m[3],mo,+m[1]),3):pose(jourDe(+m[3],mo),2,{mois:true}):pose(devine(mo,+m[1]),2,{annee:true})});
  if(!out.length)tous(/(?<![\d./\-,])(\d{1,2})\s*[./\-]\s*(20\d\d)(?!\d)/g,m=>pose(jourDe(+m[2],+m[1]),2,{mois:true}));
  if(!out.length)tous(/(?<!\d)(\d\d)(\d\d)(20[2-4]\d|[2-4]\d)(?!\d)/g,m=>pose(jourDe(+m[3],+m[2],+m[1]),1));
  if(!out.length)tous(/(?<![\d./\-,])(\d\d)\s?[./\-]\s?(\d\d)(?![\d./\-,%])/g,m=>+m[2]>12?pose(jourDe(+m[2],+m[1]),1,{mois:true}):pose(devine(+m[2],+m[1]),1,{annee:true}));
  return out}

// Lignes lues → dates classées, de la plus sûre à la moins sûre
// Regroupe les morceaux lus sur une même ligne, même un peu penchée
function ranger(lignes){
  const rang=[];for(const l of[...lignes].sort((a,b)=>a.y-b.y)){const r=rang.find(r=>Math.abs(r[0].a-l.a)<.3&&Math.abs((l.y-r[0].y)*Math.cos(r[0].a)-(l.x-r[0].x)*Math.sin(r[0].a))<.5*Math.min(l.h,r[0].h));r?r.push(l):rang.push([l])}
  for(const r of rang){const v=Math.abs(Math.sin(r[0].a))>.7;r.sort((a,b)=>v?a.y-b.y:a.x-b.x)}
  return rang}
function dates(lignes,auj){const rang=ranger(lignes),t=rang.map(r=>r.map(l=>l.t).join(' ')),M=t.map(maj),par=new Map;
  rang.forEach((r,i)=>{for(const c of trouver(t[i],auj)){
    const pres=M[i]+' '+(M[i-1]||'');if(BON.test(pres))c.pts+=2;if(MAUVAIS.test(M[i]))c.pts-=3;else if(MAUVAIS.test(M[i-1]||'')&&!BON.test(M[i]))c.pts-=2;
    c.z=r.find(l=>trouver(l.t,auj).some(x=>x.d===c.d))||r.find(l=>/\d/.test(l.t))||r[0];
    const o=par.get(c.d);if(!o||o.pts<c.pts)par.set(c.d,c)}});
  const tout=M.join(' '),type=/JUSQU|USE BY|\bDLC\b/.test(tout)?'dlc':/PREFER|BEST BEF|\bDDM\b|\bDLUO\b/.test(tout)?'ddm':'';
  return{type,dates:[...par.values()].filter(c=>c.pts>0).sort((a,b)=>b.pts-a.pts||b.d.localeCompare(a.d))}}

// Ticket de courses : toutes les lignes, de haut en bas
async function ticket(img){
  const zs=(await zones(img,1920)).filter(z=>z.h>9&&Math.abs(z.a)<.6).slice(0,260),l=[],longs=zs.filter(z=>z.l>5*z.h).map(z=>({y:z.y,a:z.a}));
  // un prix est trop court pour donner son inclinaison : on prend celle des lignes voisines
  if(longs.length)for(const z of zs){const v=longs.toSorted((a,b)=>Math.abs(a.y-z.y)-Math.abs(b.y-z.y)).slice(0,5).map(x=>x.a).sort((a,b)=>a-b);z.a=v[v.length>>1]}
  for(const z of zs){const r=await texte(img,z,0,false,.12);if(r.s>.5&&r.t)l.push({...z,...r})}
  return{rangs:ranger(l).map(r=>r.map(x=>x.t).join('  '))}}

async function analyser(img,{photo,auj}){
  const [,g]=toile(img.width,img.height);g.drawImage(img,0,0);
  const codes=await ZXingWASM.readBarcodes(g.getImageData(0,0,img.width,img.height),{formats:['EAN13','EAN8','UPCA','UPCE'],tryHarder:!!photo,maxNumberOfSymbols:1});
  let lignes=[],res={type:'',dates:[]};
  // 2e essai plus fin, puis 3e adouci : les dates imprimées en petits points se lisent mieux un peu floues
  for(const [cote,flou] of photo?[[960,0],[1472,0],[960,1.2]]:[[736,0]]){
    const zs=(await zones(img,cote)).filter(z=>z.h>7).sort((a,b)=>b.h-a.h).slice(0,photo?60:16),l=[];
    for(const z of zs){let r=await texte(img,z,flou);if(r.s<.8&&(Math.abs(z.a)>.8||photo)){const q=await texte(img,z,flou,true);if(q.s>r.s)r={...q,tour:true}}
      if(r.s>.55&&r.t)l.push({...z,...r})}
    const d=dates(l,auj);if(l.length>lignes.length)lignes=l;if(d.type&&!res.type)res.type=d.type;
    if(d.dates.length){res.dates=d.dates;break}}
  let vue='';const c=res.dates[0];
  if(c){const z={...c.z,l:c.z.l+c.z.h*.6,h:c.z.h*1.5},[t]=decouper(img,z,72,0,c.z.tour);
    const b=new Uint8Array(await(await t.convertToBlob({type:'image/jpeg',quality:.8})).arrayBuffer());let s='';for(const x of b)s+=String.fromCharCode(x);vue='data:image/jpeg;base64,'+btoa(s)}
  return{code:codes.find(c=>c.isValid&&c.text)?.text||'',type:res.type,dates:res.dates.map(({d,pts,mois,annee})=>({d,pts,mois:!!mois,annee:!!annee})),vue,
    lignes:lignes.map(({t,s,h})=>({t,s,h}))}}

if(typeof importScripts==='function'&&typeof document==='undefined')onmessage=async e=>{const {id,img,...o}=e.data;
  try{await(pret??=charger().catch(x=>{pret=null;throw x}));postMessage({id,ok:true,r:img?await(o.ticket?ticket(img):analyser(img,o)):null})}
  catch(x){postMessage({id,ok:false,err:String(x&&x.message||x)})}finally{img?.close?.()}};
if(typeof module==='object')module.exports={trouver,dates};
