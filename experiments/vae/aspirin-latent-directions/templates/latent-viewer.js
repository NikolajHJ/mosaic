'use strict';
const $ = id => document.getElementById(id);
const db = JSON.parse($('viewer-data').textContent);
$('viewer-data').remove();
const n = db.slots;
const atomWidth = db.elements.length;
const bondWidth = db.bond_types.length;
const atomBlock = n * atomWidth;
const stride = atomBlock + n * (n - 1) / 2 * bondWidth;
const state = {ray: 0, index: 0, atom: 0, pair: [0, 1], kind: 'atom', request: 0};
const palette = (() => {
  const css = getComputedStyle(document.documentElement);
  const c = document.createElement('canvas').getContext('2d');
  const color = key => {
    c.fillStyle = css.getPropertyValue(key).trim();
    c.fillRect(0, 0, 1, 1);
    return c.getImageData(0, 0, 1, 1).data;
  };
  const low = color('--heat-low'), high = color('--heat-high');
  return Array.from({length: 256}, (_, p) =>
    'rgb(' + [0, 1, 2].map(j => Math.round(low[j] + (high[j] - low[j]) * p / 255)).join(',') + ')');
})();
const heat = p => palette[Math.round(Math.min(1, Math.max(0, p)) * 255)];
const option = (parent, value, label) => parent.add(new Option(label, value));
const frame = () => db.directions[state.ray].frames[state.index];
const matrix = () => db.directions[state.ray].matrix;
const pairIndex = (a, b) => {const i=Math.min(a,b), j=Math.max(a,b); return i*(2*n-i-1)/2+j-i-1;};
const atomOffset = atom => atom * atomWidth;
const bondOffset = (a, b) => atomBlock + pairIndex(a,b) * bondWidth;
const selectedOffset = () => state.kind === 'atom' ? atomOffset(state.atom) : bondOffset(...state.pair);

function svgNode(tag, attrs, value) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k,v] of Object.entries(attrs)) element.setAttribute(k, v);
  if (value !== undefined) element.textContent = value;
  return element;
}

function report(error) {
  $('error').textContent = error.message || String(error);
  $('error').hidden = false;
}

async function changeDirection(index) {
  const request = ++state.request;
  const ray = db.directions[index];
  $('controls').setAttribute('aria-busy', 'true');
  $('distance').disabled = true;
  try {
    if (!ray.matrix) {
      const bytes = Uint8Array.from(atob(ray.packed), c => c.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      ray.matrix = new Float32Array(await new Response(stream).arrayBuffer());
      if (ray.matrix.length !== stride * ray.frames.length) throw Error('Wrong probability data length');
    }
    if (request === state.request) {
      state.ray = index;
      drawProfile();
      render();
    }
  } catch (error) {
    if (request === state.request) report(error);
  } finally {
    if (request === state.request) {
      $('distance').disabled = false;
      $('controls').setAttribute('aria-busy', 'false');
    }
  }
}

function chooseAtom(slot) {
  state.atom = slot;
  state.kind = 'atom';
  $('atom-choice').value = slot;
  drawProfile();
  render();
}

function chooseBond(a, b) {
  if (a === b) b = (a + 1) % n;
  state.pair = [Math.min(a,b), Math.max(a,b)];
  state.kind = 'bond';
  $('pair-first').value = state.pair[0];
  $('pair-second').value = state.pair[1];
  drawProfile();
  render();
}

function drawMolecule(f) {
  const root = $('molecule');
  const width = 620, height = 350;
  root.setAttribute('viewBox', '0 0 620 350');
  root.replaceChildren(svgNode('title', {}, 'Argmax graph at L2 distance ' + f.distance));
  const sx = Math.max(.25, ...f.xy.map(p => Math.abs(p[0])));
  const sy = Math.max(.25, ...f.xy.map(p => Math.abs(p[1])));
  const scale = Math.min((width-70)/(2*sx), (height-60)/(2*sy), 76);
  const points = new Map();
  let next = 0;
  f.atoms.forEach((value,i) => {
    if (!value) return;
    const [x,y] = f.xy[next++];
    points.set(i, [width/2 + x*scale, height/2 - y*scale]);
  });
  for (const [a,b,type] of f.bonds) {
    const [x1,y1] = points.get(a), [x2,y2] = points.get(b);
    const length = Math.hypot(x2-x1,y2-y1) || 1;
    const dx = (y1-y2)/length*2.7, dy=(x2-x1)/length*2.7;
    const selected = state.kind === 'bond' && a === state.pair[0] && b === state.pair[1];
    const g = svgNode('g', {stroke: selected ? 'var(--orange)' : 'var(--muted)'});
    const label = db.bond_types[type];
    const offsets = label === 'DOUBLE' ? [-1,1] : label === 'TRIPLE' ? [-1.4,0,1.4] : [0];
    for (const o of offsets) {
      const attrs = {x1:x1+dx*o,y1:y1+dy*o,x2:x2+dx*o,y2:y2+dy*o,'stroke-width':2};
      if (label === 'AROMATIC') attrs['stroke-dasharray'] = '5 3';
      g.append(svgNode('line', attrs));
    }
    g.append(svgNode('line',{x1,y1,x2,y2,stroke:'transparent','stroke-width':14}),
      svgNode('title', {}, 'Slots '+(a+1)+'–'+(b+1)+': '+label));
    g.style.cursor = 'pointer';
    g.onclick = () => chooseBond(a,b);
    root.append(g);
  }
  for (const [slot,[x,y]] of points) {
    const element = db.elements[f.atoms[slot]];
    const selected = state.kind === 'atom' && slot === state.atom;
    const color = ({N:'--blue',O:'--red',S:'--orange',F:'--green',Cl:'--teal'})[element] || '--ink';
    const group = svgNode('g', {});
    group.append(svgNode('circle',{cx:x,cy:y,r:13,fill:'var(--surface)',
      stroke:selected?'var(--blue)':'none','stroke-width':2}),
      svgNode('text',{x,y:y+4,'text-anchor':'middle',fill:'var('+color+')','font-size':12},
        element + ($('numbers').checked ? slot+1 : '')),
      svgNode('title', {}, 'Slot '+(slot+1)+': '+element));
    group.style.cursor = 'pointer';
    group.onclick = () => chooseAtom(slot);
    root.append(group);
  }
  $('molecule-status').textContent = (f.sanitized ? 'RDKit accepted' : 'RDKit rejected') +
    ' · ' + f.heavy_atoms + ' atoms · ' + f.fragments + ' component(s)' +
    (f.aromatic_rings === null ? '' : ' · ' + f.aromatic_rings + ' aromatic ring(s)') +
    ' · ' + f.layout;
  $('molecule-status').className = f.sanitized ? 'status-ok' : 'status-bad';
  $('graph-key').textContent = f.smiles || f.error || 'No canonical SMILES';
}

const atomCells = [];
const table = document.createElement('table');
const header = table.createTHead().insertRow();
for (const label of ['Slot', ...db.elements]) {
  const th = document.createElement('th');
  th.textContent = label;
  th.scope = 'col';
  header.append(th);
}
const tbody = table.createTBody();
for (let i=0; i<n; i++) {
  for (const id of ['atom-choice','pair-first','pair-second']) option($(id), i, String(i+1));
  const row = tbody.insertRow();
  const label = document.createElement('th');
  label.scope = 'row';
  label.textContent = i+1;
  row.append(label);
  atomCells.push(db.elements.map(element => {
    const button = document.createElement('button');
    button.className = 'probability-cell';
    button.onclick = () => chooseAtom(i);
    row.insertCell().append(button);
    return button;
  }));
}
$('atom-matrix').append(table);
$('pair-second').value = 1;
option($('bond-channel'),'existence','Bond existence');
db.bond_types.forEach((value,i) => option($('bond-channel'),i,value));
db.directions.forEach((_,i) => option($('direction'),i,'Direction '+(i+1)));

const canvas = $('bond-matrix');
const cell = 12, margin = 30, extent = margin+n*cell;
canvas.width = canvas.height = extent;
const ctx = canvas.getContext('2d');

function drawMatrices(f, offset) {
  const data = matrix();
  atomCells.forEach((cells,i) => {
    tbody.rows[i].classList.toggle('atom-row-selected', state.kind === 'atom' && state.atom === i);
    cells.forEach((button,j) => {
      const p = data[offset+atomOffset(i)+j];
      button.textContent = (p*100).toFixed(1)+'%';
      button.title = button.ariaLabel = 'Slot '+(i+1)+' · '+db.elements[j]+' · '+String(p);
      button.style.background = heat(p);
      button.style.color = p > .55 ? '#fff' : 'var(--ink)';
      button.style.fontWeight = f.atoms[i] === j ? '700' : '400';
    });
  });
  const channel = $('bond-channel').value;
  ctx.clearRect(0,0,extent,extent);
  for (let i=0; i<n; i++) for (let j=i+1; j<n; j++) {
    const position = offset+bondOffset(i,j);
    const p = channel === 'existence' ? 1-data[position] : data[position+Number(channel)];
    ctx.fillStyle = heat(p);
    ctx.fillRect(margin+j*cell,margin+i*cell,cell-1,cell-1);
    ctx.fillRect(margin+i*cell,margin+j*cell,cell-1,cell-1);
  }
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--ink');
  ctx.font = '12px system-ui';
  ctx.textAlign = 'center';
  for (let i=0; i<n; i++) if (i===0 || (i+1)%5===0) {
    ctx.fillText(i+1,margin+i*cell+cell/2,20);
    ctx.fillText(i+1,14,margin+i*cell+10);
  }
  const [a,b] = state.pair;
  ctx.strokeStyle = '#d18728';
  ctx.lineWidth = 2;
  ctx.strokeRect(margin+b*cell,margin+a*cell,cell,cell);
  ctx.strokeRect(margin+a*cell,margin+b*cell,cell,cell);
}

canvas.onclick = e => {
  const rect = canvas.getBoundingClientRect();
  const a = Math.floor(((e.clientY-rect.top)*extent/rect.height-margin)/cell);
  const b = Math.floor(((e.clientX-rect.left)*extent/rect.width-margin)/cell);
  if (a>=0 && b>=0 && a<n && b<n && a!==b) chooseBond(a,b);
};

const px = d => 50 + d/16*570;
const py = p => 176 - p*151;
function drawProfile() {
  if (!matrix()) return;
  const labels = state.kind === 'atom' ? db.elements : db.bond_types;
  const colors = ['#65758c','#287ab5','#b84961','#228268','#d6821f','#8a61b6','#167a87','#bd5b29','#966336','#628e30'];
  const root = svgNode('svg',{viewBox:'0 0 640 205',role:'img','aria-label':'Selected probabilities by L2 distance'});
  for (const value of [0,.25,.5,.75,1]) {
    const y = py(value);
    root.append(svgNode('line',{x1:50,x2:620,y1:y,y2:y,class:'chart-grid'}),
      svgNode('text',{x:42,y:y+4,'text-anchor':'end'},value));
  }
  for (const d of [0,4,8,12,16]) root.append(svgNode('text',{x:px(d),y:194,'text-anchor':'middle'},d));
  root.append(svgNode('text',{x:50,y:14},'Probability by L2 distance'));
  const legend = $('profile-legend');
  legend.replaceChildren();
  const offset = selectedOffset();
  labels.forEach((label,j) => {
    const points = db.directions[state.ray].frames.map((f,i) =>
      px(f.distance)+','+py(matrix()[i*stride+offset+j])).join(' ');
    root.append(svgNode('polyline',{points,fill:'none',stroke:colors[j],'stroke-width':1.8}));
    const item = document.createElement('span');
    const swatch = document.createElement('i');
    swatch.className = 'swatch';
    swatch.style.background = colors[j];
    item.append(swatch,document.createTextNode(label));
    legend.append(item);
  });
  root.append(svgNode('line',{id:'cursor',class:'chart-cursor',x1:0,x2:0,y1:25,y2:176}));
  $('profile').replaceChildren(root);
}

function showIndex(index) {
  state.index = Math.min(64,Math.max(0,index));
  render();
}

function render() {
  if (!matrix()) return;
  const f = frame(), distance = f.distance, offset = state.index*stride;
  $('distance').value = distance;
  $('distance-value').textContent = 'd = '+distance.toFixed(2);
  $('back').disabled = state.index === 0;
  $('forward').disabled = state.index === 64;
  drawMolecule(f);
  drawMatrices(f,offset);
  const labels = state.kind === 'atom' ? db.elements : db.bond_types;
  $('selected-kind').textContent = state.kind === 'atom' ? 'Atom slot '+(state.atom+1) :
    'Bond slots '+(state.pair[0]+1)+'–'+(state.pair[1]+1)+' · conditional';
  const base = offset + selectedOffset();
  const entries = labels.map((label,j) => {
    const item = document.createElement('div'), head = document.createElement('strong');
    const p = document.createElement('span');
    head.textContent = label;
    p.textContent = String(matrix()[base+j]);
    item.append(head,p);
    return item;
  });
  $('values').replaceChildren(...entries);
  $('cursor').setAttribute('x1',px(distance));
  $('cursor').setAttribute('x2',px(distance));
}

$('direction').onchange = e => changeDirection(Number(e.target.value));
$('distance').oninput = e => showIndex(Math.round(Number(e.target.value)*4));
$('back').onclick = () => showIndex(state.index-1);
$('forward').onclick = () => showIndex(state.index+1);
$('atom-choice').onchange = e => chooseAtom(Number(e.target.value));
for (const id of ['pair-first','pair-second']) $(id).onchange = () =>
  chooseBond(Number($('pair-first').value),Number($('pair-second').value));
$('bond-channel').onchange = render;
$('numbers').onchange = render;
changeDirection(0);
