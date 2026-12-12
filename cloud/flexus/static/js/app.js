// 公共工具
async function apiGet(url){
  const r = await fetch(url);
  const j = await r.json();
  if (j.code !== 0) throw new Error(j.msg || '请求失败');
  return j.data;
}
function el(id){ return document.getElementById(id); }
function esc(s){
  return String(s == null ? '' : s).replace(/[&<>"]/g, c => (
    { '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;' }[c]
  ));
}
function levelClass(level){ return { '轻度':'light','中度':'mid','重度':'heavy' }[level] || 'light'; }
function levelColor(level){ return { '轻度':'#2E9E5B','中度':'#E8833A','重度':'#D9463E' }[level] || '#8F959E'; }
async function withLoading(btn, fn){
  if (!btn) return fn();
  const t = btn.textContent;
  btn.disabled = true; btn.textContent = '处理中…';
  try { return await fn(); }
  finally { btn.disabled = false; btn.textContent = t; }
}
function emptyHtml(text){
  return '<div class="empty">'
    + '<svg viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2"/>'
    + '<path d="M8 10h8M8 14h5"/></svg><div>' + esc(text) + '</div></div>';
}