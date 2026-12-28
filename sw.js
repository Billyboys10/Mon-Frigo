// Garde l'appli sur le téléphone : elle s'ouvre sans internet.
const CACHE = 'mon-frigo-2'; // changer le numéro si la liste des fichiers change
const LECTEUR = 'mon-frigo-lecteur-2'; // changer le numéro si un fichier de lib/ change
const FICHIERS = ['./', 'index.html', 'manifest.webmanifest', 'icon-180.png', 'icon-512.png', 'recettes.json'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(FICHIERS)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => e.waitUntil(
  caches.keys().then(l => Promise.all(l.filter(n => n.startsWith('mon-frigo') && n !== LECTEUR && n !== CACHE).map(n => caches.delete(n))))
    .then(() => self.clients.claim())));

self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== location.origin) return;
  // Lecteur de photos (6 Mo) : téléchargé une seule fois, puis toujours lu sur le téléphone.
  if (new URL(e.request.url).pathname.includes('/lib/')) {
    e.respondWith(caches.open(LECTEUR).then(async c => {
      const deja = await c.match(e.request);
      if (deja) return deja;
      const r = await fetch(e.request, { cache: 'no-cache' });
      if (r.ok) e.waitUntil(c.put(e.request, r.clone()));
      return r;
    }));
    return;
  }
  // Le reste : répond avec la copie locale, puis la met à jour en arrière-plan.
  const maj = fetch(e.request).then(async r => {
    if (r.ok) await (await caches.open(CACHE)).put(e.request, r.clone());
    return r;
  });
  e.waitUntil(maj.catch(() => {}));
  e.respondWith(caches.open(CACHE).then(c => c.match(e.request, { ignoreSearch: true })).then(r => r || maj));
});
