// The control panel at the top left: segment and volume lists, sliders, toggles, and the two lines of text.
import { $ } from './ui.js';
import { VOLUME_NAMES, DEFAULT_VOLUMES, TOGGLES, segmentLabel } from './config.js';

export class ControlPanel {
  constructor() {
    for (const t of TOGGLES) {                   // the check boxes exist from the start, so the panel has its final height
      const label = document.createElement('label'), input = document.createElement('input');
      input.type = 'checkbox'; input.id = t.id; input.checked = !!t.checked;
      label.title = t.title; label.append(input, t.label); $('checks').append(label);
    }
  }

  // The list of segments; choosing another one reloads the page with it.
  showSegments(names, current, query) {
    names.forEach(n => $('seg').add(new Option(segmentLabel(n), n))); $('seg').value = current;
    $('seg').addEventListener('change', e => { query.set('seg', e.target.value); location.search = query.toString(); });
  }

  // Wire the controls to the scene.  The viewer is told what needs new data or concerns more than the scene:
  // onVolume() another volume, onThreshold(T), onDepthScale(f).
  connect(segment, scene, { onVolume, onThreshold, onDepthScale }) {
    const { D, index } = segment;
    index.volumes.forEach(v => $('vol').add(new Option(VOLUME_NAMES[v.key] || v.title, v.key)));
    const first = DEFAULT_VOLUMES.find(k => index.volumes.some(v => v.key === k));
    if (first) $('vol').value = first;
    $('vol').addEventListener('change', () => onVolume());
    $('thr').addEventListener('input', e => onThreshold(+e.target.value));
    $('zlo').max = $('zhi').max = D - 1; $('zhi').value = D - 1;
    const layers = () => { scene.setLayerRange(+$('zlo').value, +$('zhi').value); $('zloVal').textContent = $('zlo').value; $('zhiVal').textContent = $('zhi').value; };
    $('zlo').addEventListener('input', layers); $('zhi').addEventListener('input', layers); layers();
    $('zs').addEventListener('input', e => onDepthScale(+e.target.value));
    const size = () => { scene.setPointSize(+$('ps').value); $('psVal').textContent = $('ps').value; };
    $('ps').addEventListener('input', size); size();
    for (const t of TOGGLES) {
      const apply = () => t.apply(scene, $(t.id).checked);
      $(t.id).addEventListener('change', apply); apply();
    }
  }

  get volume() { return $('vol').value; }
  get defaultDepthScale() { return +$('zs').defaultValue; }     // the value written in viewer.html

  // T on the slider and beside it, and how many of the N voxels are shown.
  showThreshold(T, shown, N) {
    $('thr').value = T; $('thrVal').textContent = T;
    $('count').textContent = `${shown.toLocaleString()} of ${N.toLocaleString()} voxels`;
  }

  showDepthScale(f) { $('zsVal').textContent = f.toFixed(1) + '×'; }

  note(text) { $('note').textContent = text; }
}
