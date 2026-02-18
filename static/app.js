/* ============================================================
   Polymarket Tracker — frontend
   ============================================================ */

const PAGE_SIZE = 50;

let state = {
  traders:         [],
  selectedAddress: null,   // null = show all
  filterSide:      "",
  page:            0,
  totalTrades:     0,
};

// ----------------------------------------------------------------
// API helpers
// ----------------------------------------------------------------

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(body.error || `HTTP ${r.status}`);
  }
  return r.json();
}

// ----------------------------------------------------------------
// Render helpers
// ----------------------------------------------------------------

function shortAddr(addr) {
  if (!addr) return "";
  return addr.slice(0, 6) + "…" + addr.slice(-4);
}

function displayName(t) {
  return t.username || t.name || shortAddr(t.address);
}

function formatTime(ts) {
  if (!ts) return "—";
  // ts is unix seconds or milliseconds
  const ms = ts > 1e12 ? ts : ts * 1000;
  const d = new Date(ms);
  const now = Date.now();
  const diff = now - ms;

  if (diff < 60_000)  return "just now";
  if (diff < 3600_000) return Math.floor(diff / 60_000) + "m ago";
  if (diff < 86400_000) return Math.floor(diff / 3600_000) + "h ago";
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

function formatNum(n, decimals = 2) {
  if (n == null || n === "") return "—";
  return parseFloat(n).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function avatarImg(url, cls) {
  if (url) return `<img src="${url}" class="${cls}" alt="" onerror="this.style.display='none';this.nextElementSibling.style.display='flex';" />
    <span class="${cls.replace("avatar", "avatar-ph")}" style="display:none">👤</span>`;
  return `<span class="${cls.replace("avatar", "avatar-ph")}">👤</span>`;
}

function sideBadge(side) {
  if (!side) return `<span class="badge badge-other">—</span>`;
  const s = side.toUpperCase();
  if (s === "BUY")  return `<span class="badge badge-buy">Buy</span>`;
  if (s === "SELL") return `<span class="badge badge-sell">Sell</span>`;
  return `<span class="badge badge-other">${side}</span>`;
}

function outcomeSpan(outcome) {
  if (!outcome) return "—";
  const o = String(outcome).toLowerCase();
  if (o === "yes" || o === "1") return `<span class="outcome-yes">Yes</span>`;
  if (o === "no"  || o === "0") return `<span class="outcome-no">No</span>`;
  return outcome;
}

// ----------------------------------------------------------------
// Traders sidebar
// ----------------------------------------------------------------

function renderTraderList() {
  const ul = document.getElementById("trader-list");
  if (!state.traders.length) {
    ul.innerHTML = `<li style="padding:16px;color:var(--text2);font-size:12px;">No traders yet. Click + Add to start.</li>`;
    return;
  }
  ul.innerHTML = state.traders.map(t => `
    <li class="trader-item ${t.address === state.selectedAddress ? "active" : ""}"
        data-addr="${t.address}">
      ${avatarImg(t.profile_image, "trader-avatar")}
      <div class="trader-meta">
        <div class="trader-meta-name">${escHtml(displayName(t))}</div>
        <div class="trader-meta-addr">${shortAddr(t.address)}</div>
      </div>
    </li>
  `).join("");

  ul.querySelectorAll(".trader-item").forEach(el => {
    el.addEventListener("click", () => selectTrader(el.dataset.addr));
  });
}

function renderProfileCard(trader) {
  const card = document.getElementById("profile-card");
  if (!trader) { card.classList.add("hidden"); return; }

  document.getElementById("profile-name").textContent     = trader.name || trader.username || shortAddr(trader.address);
  document.getElementById("profile-username").textContent = trader.username ? "@" + trader.username : "";
  document.getElementById("profile-bio").textContent      = trader.bio || "";
  document.getElementById("profile-address").textContent  = trader.address;

  const img = document.getElementById("profile-avatar");
  const ph  = card.querySelector(".profile-avatar-placeholder");
  if (trader.profile_image) {
    img.src = trader.profile_image;
    img.classList.remove("hidden");
    ph.classList.add("hidden");
    img.onerror = () => { img.classList.add("hidden"); ph.classList.remove("hidden"); };
  } else {
    img.classList.add("hidden");
    ph.classList.remove("hidden");
  }

  const links = [];
  if (trader.twitter) {
    const handle = trader.twitter.replace(/^@/, "");
    links.push(`<a href="https://twitter.com/${handle}" target="_blank">🐦 @${handle}</a>`);
  }
  if (trader.website) {
    links.push(`<a href="${escHtml(trader.website)}" target="_blank">🔗 Website</a>`);
  }
  links.push(`<a href="https://polymarket.com/profile/${trader.address}" target="_blank">📈 Polymarket</a>`);
  document.getElementById("profile-links").innerHTML = links.join("");

  document.getElementById("btn-untrack").dataset.addr = trader.address;
  card.classList.remove("hidden");
}

// ----------------------------------------------------------------
// Trades table
// ----------------------------------------------------------------

async function loadTrades() {
  const tbody  = document.getElementById("trades-tbody");
  const empty  = document.getElementById("empty-state");
  const loading = document.getElementById("loading-state");
  const pagination = document.getElementById("pagination");

  loading.classList.remove("hidden");
  tbody.innerHTML = "";
  empty.classList.add("hidden");
  pagination.classList.add("hidden");

  const params = new URLSearchParams({
    limit:  PAGE_SIZE,
    offset: state.page * PAGE_SIZE,
  });
  if (state.selectedAddress) params.set("address", state.selectedAddress);
  if (state.filterSide)      params.set("side",    state.filterSide);

  let trades = [];
  try {
    trades = await api(`/api/trades?${params}`);
  } catch (e) {
    console.error(e);
  }
  loading.classList.add("hidden");

  if (!trades.length) {
    empty.classList.remove("hidden");
    return;
  }

  tbody.innerHTML = trades.map(t => {
    const trader = state.traders.find(x => x.address === t.trader_address) || {};
    const name   = t.username || t.name || shortAddr(t.trader_address);
    return `<tr>
      <td>
        <div class="td-trader">
          ${avatarImg(t.profile_image, "td-avatar")}
          <div>
            <div class="td-name" title="${escHtml(t.trader_address)}">${escHtml(name)}</div>
            <div class="td-addr">${shortAddr(t.trader_address)}</div>
          </div>
        </div>
      </td>
      <td class="td-market" title="${escHtml(t.market_question || "")}">${escHtml(t.market_question || "—")}</td>
      <td>${outcomeSpan(t.outcome)}</td>
      <td>${sideBadge(t.side)}</td>
      <td class="num">${formatNum(t.size, 0)}</td>
      <td class="num">${t.price != null ? (parseFloat(t.price) * 100).toFixed(1) + "¢" : "—"}</td>
      <td class="num">$${formatNum(t.usd_size)}</td>
      <td class="td-time">${formatTime(t.timestamp)}</td>
    </tr>`;
  }).join("");

  // pagination controls
  const hasPrev = state.page > 0;
  const hasNext = trades.length === PAGE_SIZE;
  if (hasPrev || hasNext) {
    pagination.classList.remove("hidden");
    document.getElementById("btn-prev").disabled = !hasPrev;
    document.getElementById("btn-next").disabled = !hasNext;
    document.getElementById("page-label").textContent = `Page ${state.page + 1}`;
  }
}

// ----------------------------------------------------------------
// Stats
// ----------------------------------------------------------------

async function loadStats() {
  try {
    const s = await api("/api/stats");
    document.getElementById("stats-badge").textContent =
      `${s.traders} trader${s.traders !== 1 ? "s" : ""} · ${s.trades} trades`;
  } catch (_) {}
}

// ----------------------------------------------------------------
// State changes
// ----------------------------------------------------------------

async function loadTraders() {
  state.traders = await api("/api/traders");
  renderTraderList();
}

function selectTrader(address) {
  state.selectedAddress = address;
  state.page = 0;
  const trader = state.traders.find(t => t.address === address);
  document.getElementById("feed-title").textContent = trader ? `Trades — ${displayName(trader)}` : "All Trades";
  document.getElementById("btn-show-all").classList.toggle("hidden", !address);
  renderTraderList();
  renderProfileCard(trader || null);
  loadTrades();
}

function showAll() {
  state.selectedAddress = null;
  state.page = 0;
  document.getElementById("feed-title").textContent = "All Trades";
  document.getElementById("btn-show-all").classList.add("hidden");
  document.getElementById("profile-card").classList.add("hidden");
  renderTraderList();
  loadTrades();
}

// ----------------------------------------------------------------
// Security
// ----------------------------------------------------------------

function escHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ----------------------------------------------------------------
// Event wiring
// ----------------------------------------------------------------

function wire() {
  // open/close add form
  document.getElementById("btn-add-open").addEventListener("click", () => {
    document.getElementById("add-form").classList.toggle("hidden");
    document.getElementById("add-address").focus();
  });
  document.getElementById("btn-add-cancel").addEventListener("click", () => {
    document.getElementById("add-form").classList.add("hidden");
    document.getElementById("add-address").value = "";
    hideAddError();
  });

  // submit add form
  document.getElementById("btn-add-submit").addEventListener("click", addTrader);
  document.getElementById("add-address").addEventListener("keydown", e => {
    if (e.key === "Enter") addTrader();
  });

  // remove trader
  document.getElementById("btn-untrack").addEventListener("click", async e => {
    const addr = e.currentTarget.dataset.addr;
    if (!confirm(`Remove trader ${shortAddr(addr)} and all their trades?`)) return;
    await api(`/api/traders/${addr}`, { method: "DELETE" });
    if (state.selectedAddress === addr) showAll();
    state.traders = state.traders.filter(t => t.address !== addr);
    renderTraderList();
    loadStats();
    loadTrades();
  });

  // show all
  document.getElementById("btn-show-all").addEventListener("click", showAll);

  // side filter
  document.getElementById("filter-side").addEventListener("change", e => {
    state.filterSide = e.target.value;
    state.page = 0;
    loadTrades();
  });

  // refresh all
  document.getElementById("btn-refresh-all").addEventListener("click", refreshAll);

  // pagination
  document.getElementById("btn-prev").addEventListener("click", () => { state.page--; loadTrades(); });
  document.getElementById("btn-next").addEventListener("click", () => { state.page++; loadTrades(); });
}

async function addTrader() {
  const input = document.getElementById("add-address");
  const address = input.value.trim().toLowerCase();
  if (!address) return;
  hideAddError();

  const btn = document.getElementById("btn-add-submit");
  btn.disabled = true;
  btn.textContent = "Adding…";

  try {
    const trader = await api("/api/traders", {
      method: "POST",
      body: JSON.stringify({ address }),
    });
    input.value = "";
    document.getElementById("add-form").classList.add("hidden");
    await loadTraders();
    loadStats();
    selectTrader(trader.address);
  } catch (e) {
    showAddError(e.message || "Failed to add trader");
  } finally {
    btn.disabled = false;
    btn.textContent = "Track";
  }
}

async function refreshAll() {
  const btn = document.getElementById("btn-refresh-all");
  btn.disabled = true;
  btn.textContent = "Refreshing…";
  try {
    for (const t of state.traders) {
      await api(`/api/traders/${t.address}/refresh`, { method: "POST" }).catch(() => {});
    }
    await loadTraders();
    loadStats();
    loadTrades();
    document.getElementById("last-refresh").textContent =
      "Refreshed " + new Date().toLocaleTimeString();
  } finally {
    btn.disabled = false;
    btn.textContent = "⟳ Refresh";
  }
}

function showAddError(msg) {
  const el = document.getElementById("add-error");
  el.textContent = msg;
  el.classList.remove("hidden");
}
function hideAddError() {
  document.getElementById("add-error").classList.add("hidden");
}

// ----------------------------------------------------------------
// Auto-refresh every 30 s
// ----------------------------------------------------------------

function startAutoRefresh() {
  setInterval(async () => {
    await loadTraders();
    loadStats();
    loadTrades();
    document.getElementById("last-refresh").textContent =
      "Updated " + new Date().toLocaleTimeString();
  }, 30_000);
}

// ----------------------------------------------------------------
// Bootstrap
// ----------------------------------------------------------------

async function init() {
  wire();
  await loadTraders();
  await loadStats();
  await loadTrades();
  document.getElementById("btn-show-all").classList.add("hidden");
  startAutoRefresh();
}

document.addEventListener("DOMContentLoaded", init);
