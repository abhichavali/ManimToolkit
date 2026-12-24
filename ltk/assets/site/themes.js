// The settings menu. The theme is kept in this browser; every page of the site wears it. T goes to the next one.
{
  const box = document.getElementById('look'), root = document.documentElement;
  const names = ['Black', 'Chalkboard', 'Blueprint', 'Darkroom', 'Aubergine', 'Walnut'], ids = names.map(n => n.toLowerCase());
  box.innerHTML = '<summary>Settings</summary><fieldset><legend>Theme</legend>' + names.map((n, i) =>
    `<label data-look="${ids[i]}"><input type="radio" name="look" id="look-${ids[i]}" value="${ids[i]}"><span>${n}</span></label>`).join('') + '</fieldset>';
  const wear = id => {
    id = ids.includes(id) ? id : ids[0];
    root.dataset.look = id;
    document.getElementById('look-' + id).checked = true;
    return id;
  };
  const choose = id => { wear(id); try { localStorage.setItem('ltk:theme', id); } catch (e) { } };
  wear(root.dataset.look);
  box.addEventListener('change', ev => choose(ev.target.value));
  addEventListener('storage', ev => { if (ev.key === 'ltk:theme') wear(ev.newValue); });  // chosen in another tab
  document.addEventListener('pointerdown', ev => { if (!box.contains(ev.target)) box.open = false; });
  document.addEventListener('keydown', ev => {
    if (ev.key === 'Escape' && box.open) { box.open = false; box.firstChild.focus(); }
    const typing = /TEXTAREA|SELECT/.test(ev.target.tagName) || ev.target.tagName === 'INPUT' && ev.target.type !== 'radio';
    if (ev.key.toLowerCase() === 't' && !typing && !ev.metaKey && !ev.ctrlKey && !ev.altKey) choose(ids[(ids.indexOf(root.dataset.look) + 1) % ids.length]);
  });
}
