// The Colosseum's loudness evened out on touch screens: the walk starts in the west passage, where the crowd is 16 to 19 dB
// quieter than in the arena, and a phone's speaker gave nothing of it, so the sound seemed to start only on the sand
// (a Samsung S25, 2026-12-26). A compressor between the game's sound and the speaker lifts what is quiet and leaves the
// arena as loud as it was. ?loudness=0: the game's own mix
if (/colosseum/i.test(document.title) && query.get('loudness') !== '0'
    && ((window.matchMedia && matchMedia('(pointer: coarse)').matches && navigator.maxTouchPoints > 0) || query.get('touch') === '1')) {
  let last = null;
  setInterval(() => {
    const node = window.Module && Module.ueAudioNode;   // the engine makes a new one when the sound device changes
    if (!node || node === last) return;
    last = node;
    try {
      const c = node.context, even = c.createDynamicsCompressor();   // it makes up the lost loudness by itself
      even.threshold.value = -45; even.knee.value = 10; even.ratio.value = 2.5; even.attack.value = 0.01; even.release.value = 0.4;
      const lift = c.createGain();
      lift.gain.value = 1.6;   // +4 dB: the arena as loud as without this, peaks at about 0.8 of full scale
      even.connect(lift); lift.connect(c.destination);
      node.connect(even);
      node.disconnect(c.destination);
      console.log('PAGE SOUND evened out');
    } catch (e) { console.log('PAGE SOUND not evened out: ' + e); }
  }, 300);
}
