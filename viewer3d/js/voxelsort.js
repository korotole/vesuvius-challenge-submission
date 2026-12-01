// All voxels of a box of D layers and L x L px, ordered by descending value (counting sort), so that the
// voxels at or above a threshold T are the first ge[T] ones.
//   pos: Int16Array (x, y, layer) per voxel, val: Uint8Array, ge: Uint32Array(257), ge[T] = number of voxels >= T
export function sortVoxels(v, D, L) {
  const N = D * L * L, cnt = new Uint32Array(257), off = new Uint32Array(256), ge = new Uint32Array(257);
  for (let i = 0; i < N; i++) cnt[v[i]]++;
  for (let k = 254; k >= 0; k--) off[k] = off[k + 1] + cnt[k + 1];
  for (let k = 255; k >= 0; k--) ge[k] = ge[k + 1] + cnt[k];
  const pos = new Int16Array(N * 3), val = new Uint8Array(N); let i = 0;
  for (let z = 0; z < D; z++) for (let y = 0; y < L; y++) for (let x = 0; x < L; x++, i++) {
    const j = off[v[i]]++; pos[3 * j] = x; pos[3 * j + 1] = y; pos[3 * j + 2] = z; val[j] = v[i]; }
  return { pos, val, ge, N };
}

// The threshold at which the strongest `share` of the voxels is shown.
export function startThreshold(ge, N, share) {
  let T = 255; while (T > 1 && ge[T] < N * share) T--;
  return T;
}
