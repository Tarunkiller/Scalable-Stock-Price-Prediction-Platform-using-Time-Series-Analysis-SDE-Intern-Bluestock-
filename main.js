// Full StockWise Advanced Analytical Suite
const assets = [
  { symbol: 'GOOGL', name: 'Alphabet Inc.', startPrice: 110.5, volatility: 0.015, drift: 0.0003, marketCap: '1.82T' },
  { symbol: 'TSLA', name: 'Tesla Inc.', startPrice: 205.2, volatility: 0.038, drift: 0.0001, marketCap: '584B' },
  { symbol: 'MSFT', name: 'Microsoft Corp.', startPrice: 232.0, volatility: 0.012, drift: 0.00038, marketCap: '3.12T' },
  { symbol: 'UBER', name: 'Uber Technologies', startPrice: 42.1, volatility: 0.026, drift: 0.00022, marketCap: '148B' },
  { symbol: 'AAPL', name: 'Apple Inc.', startPrice: 125.0, volatility: 0.011, drift: 0.00031, marketCap: '2.84T' },
  { symbol: 'NVDA', name: 'Nvidia Corp.', startPrice: 138.4, volatility: 0.045, drift: 0.00065, marketCap: '2.21T' },
  { symbol: 'AMZN', name: 'Amazon.com, Inc.', startPrice: 154.2, volatility: 0.018, drift: 0.00025, marketCap: '1.92T' }
];

// App In-Memory Storage & Local State
let users = JSON.parse(localStorage.getItem('SW_users') || '[]');
let currentUser = JSON.parse(localStorage.getItem('SW_currentUser') || 'null');

let currentTab = 'portfolio';
let selectedAsset = assets[0];
let historicalData = {}; // Stores complete real-time market data points

const newsHeadlines = [
  { text: "reports enterprise computing expansion, beating analysts' consensus.", impact: 0.042, dir: 'up' },
  { text: "announces restructuring to reduce manufacturing expenses.", impact: -0.032, dir: 'down' },
  { text: "secures breakthrough regulatory AI model approvals.", impact: 0.058, dir: 'up' },
  { text: "experiences short-term supply chain logistical friction.", impact: -0.026, dir: 'down' },
  { text: "launches innovative subscription services.", impact: 0.031, dir: 'up' }
];

// Generate real-world historical market trends (5Y = 1260 days)
function generateHistoricalDataset() {
  const days = 1260;
  assets.forEach(asset => {
    let prices = [];
    let price = asset.startPrice;
    
    // Controlled deterministic initial seeding
    let s = asset.symbol.charCodeAt(0) + asset.symbol.charCodeAt(1);
    for (let d = 0; d < days; d++) {
      s = (s * 9301 + 49297) % 233280;
      const randNormal = (s / 233280 - 0.5) * 2;
      
      const step = price * (asset.drift + asset.volatility * randNormal);
      price = Math.max(1.5, price + step);

      if (d > 0 && d % 220 === 0) {
        price = price * (0.85 + (s / 233280) * 0.3);
      }
      prices.push(parseFloat(price.toFixed(2)));
    }
    historicalData[asset.symbol] = prices;
  });
}

// Compute Bollinger Bounds for high quality trading tracking
function computeBollingerBands(prices, windowSize = 20) {
  let upper = [];
  let lower = [];
  let basis = [];

  for (let i = 0; i < prices.length; i++) {
    const segment = prices.slice(Math.max(0, i - windowSize), i + 1);
    const avg = segment.reduce((a, b) => a + b, 0) / segment.length;
    const variance = segment.reduce((a, b) => a + Math.pow(b - avg, 2), 0) / segment.length;
    const std = Math.sqrt(variance) || 1;

    basis.push(parseFloat(avg.toFixed(2)));
    upper.push(parseFloat((avg + 2 * std).toFixed(2)));
    lower.push(parseFloat((avg - 2 * std).toFixed(2)));
  }

  return { upper, lower, basis };
}

// Global Quantitative Technical Indicators
function calculateTechnicalMetrics(symbol) {
  const prices = historicalData[symbol] || [];
  if (prices.length === 0) return { rsi: 50, ema: 0, macd: 0 };

  const lastIndex = prices.length - 1;
  const currentPrice = prices[lastIndex];

  // 1. RSI
  let gains = 0, losses = 0;
  for (let i = lastIndex - 14; i < lastIndex; i++) {
    if (i <= 0) continue;
    const diff = prices[i] - prices[i - 1];
    if (diff > 0) gains += diff;
    else losses += Math.abs(diff);
  }
  const avgGain = gains / 14 || 1;
  const avgLoss = losses / 14 || 1;
  const rs = avgGain / avgLoss;
  const rsi = 100 - (100 / (1 + rs));

  // 2. Exponential Moving Average over 50 steps
  let ema = prices[0];
  const multiplier = 2 / (50 + 1);
  for (let i = 1; i < prices.length; i++) {
    ema = (prices[i] - ema) * multiplier + ema;
  }

  // 3. Estimated MACD
  let ema12 = prices[0], ema26 = prices[0];
  const mult12 = 2 / 13, mult26 = 2 / 27;
  for (let i = 1; i < prices.length; i++) {
    ema12 = (prices[i] - ema12) * mult12 + ema12;
    ema26 = (prices[i] - ema26) * mult26 + ema26;
  }
  const macd = ema12 - ema26;

  return {
    rsi: parseFloat(rsi.toFixed(1)),
    ema: parseFloat(ema.toFixed(2)),
    macd: parseFloat(macd.toFixed(2))
  };
}

// Core Model Forecasting Engine
function generateForecastPath(symbol, horizon, algorithm, dispersionFactor = 50) {
  const prices = historicalData[symbol] || [];
  if (prices.length === 0) return [];

  const lastPrice = prices[prices.length - 1];
  const asset = assets.find(a => a.symbol === symbol) || assets[0];
  
  let predicted = [];
  let price = lastPrice;

  for (let d = 1; d <= horizon; d++) {
    let growth = asset.drift;
    
    if (algorithm === 'lstm') {
      growth += 0.0035 * Math.sin(d / 8) + 0.001 * Math.cos(d / 3);
    } else if (algorithm === 'xgboost') {
      growth += (d % 5 === 0 ? 0.005 : -0.002);
    } else if (algorithm === 'arima') {
      growth += (0.0012 - 0.000015 * d);
    }

    const noise = (Math.random() - 0.5) * (asset.volatility * (dispersionFactor / 50));
    price = price * (1 + growth + noise);
    predicted.push(parseFloat(price.toFixed(2)));
  }

  return predicted;
}

// Session context updates
function saveActiveSession() {
  localStorage.setItem('SW_currentUser', JSON.stringify(currentUser));
  const idx = users.findIndex(u => u.email === currentUser.email);
  if (idx !== -1) {
    users[idx] = currentUser;
    localStorage.setItem('SW_users', JSON.stringify(users));
  }
}

// Master Canvas drawing algorithm with interactive hover tooltips
function drawResponsiveCanvasChart(canvasId, dataset, forecastSet = null, drawBollinger = false) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;

  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();

  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.scale(dpr, dpr);

  const width = rect.width;
  const height = rect.height;

  ctx.clearRect(0, 0, width, height);
  if (!dataset || dataset.length === 0) return;

  // Render horizontal grid lines
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.03)';
  ctx.lineWidth = 1;
  const gridRows = 5;
  for (let i = 1; i < gridRows; i++) {
    const y = (height / gridRows) * i;
    ctx.beginPath();
    ctx.moveTo(45, y);
    ctx.lineTo(width - 20, y);
    ctx.stroke();
  }

  // Calculate scaling boundaries
  const allPoints = [...dataset, ...(forecastSet || [])];
  let bands = null;
  if (drawBollinger) {
    bands = computeBollingerBands(dataset);
    allPoints.push(...bands.upper, ...bands.lower);
  }

  const minPrice = Math.min(...allPoints) * 0.98;
  const maxPrice = Math.max(...allPoints) * 1.02;

  const xCoord = (idx, total) => 45 + idx * ((width - 65) / (total - 1));
  const yCoord = (val) => height - 30 - ((val - minPrice) / (maxPrice - minPrice)) * (height - 50);

  // 1. Optional Bollinger Bands shaded overlay
  if (drawBollinger && bands) {
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.15)';
    ctx.fillStyle = 'rgba(59, 130, 246, 0.025)';
    ctx.lineWidth = 1;

    bands.upper.forEach((val, idx) => {
      const x = xCoord(idx, dataset.length);
      const y = yCoord(val);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });

    for (let idx = dataset.length - 1; idx >= 0; idx--) {
      const x = xCoord(idx, dataset.length);
      const y = yCoord(bands.lower[idx]);
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // 2. Primary Historical line
  ctx.beginPath();
  ctx.strokeStyle = '#f43f5e';
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  dataset.forEach((val, idx) => {
    const x = xCoord(idx, dataset.length);
    const y = yCoord(val);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const lastHistX = xCoord(dataset.length - 1, dataset.length);
  const lastHistY = yCoord(dataset[dataset.length - 1]);

  // 3. Forecast continuation line
  if (forecastSet && forecastSet.length > 0) {
    ctx.beginPath();
    ctx.strokeStyle = '#8b5cf6';
    ctx.lineWidth = 2.5;
    ctx.lineJoin = 'round';

    forecastSet.forEach((val, idx) => {
      const x = lastHistX + (idx + 1) * ((width - lastHistX - 20) / forecastSet.length);
      const y = yCoord(val);
      if (idx === 0) {
        ctx.moveTo(lastHistX, lastHistY);
        ctx.lineTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();
  }

  // Display axis scale labels
  ctx.fillStyle = '#8494b2';
  ctx.font = '11px Inter, sans-serif';
  ctx.fillText(`$${minPrice.toFixed(0)}`, 5, height - 25);
  ctx.fillText(`$${maxPrice.toFixed(0)}`, 5, 20);

  // Setup live mouse tooltip tracking crosshairs
  if (canvasId === 'market-chart') {
    const tt = document.getElementById('chart-tooltip');
    if (tt) {
      canvas.onmousemove = (e) => {
        const mouseX = e.offsetX;
        const total = dataset.length;
        
        // Match approximate index on plot
        const idx = Math.round(((mouseX - 45) / (width - 65)) * (total - 1));
        if (idx >= 0 && idx < total) {
          const val = dataset[idx];
          const x = xCoord(idx, total);
          const y = yCoord(val);

          tt.style.display = 'flex';
          tt.style.left = `${x + 10}px`;
          tt.style.top = `${y - 10}px`;
          tt.innerHTML = `
            <span class="txt-bold" style="color:#f43f5e">Price: $${val.toFixed(2)}</span>
            <span style="color:#8494b2">Step: ${idx} / ${total}</span>
          `;
        }
      };

      canvas.onmouseleave = () => { tt.style.display = 'none'; };
    }
  }
}

// Scrolling Ticker track ribbon engine
function startLiveTickerRibbon() {
  const track = document.getElementById('ticker-scroll-track');
  if (!track) return;

  track.innerHTML = '';
  assets.forEach(asset => {
    const prices = historicalData[asset.symbol] || [0];
    const curPrice = prices[prices.length - 1];
    const initialPrice = prices[0];
    const change = (((curPrice - initialPrice) / initialPrice) * 100).toFixed(1);
    const sign = change >= 0 ? '+' : '';
    const status = change >= 0 ? 'positive' : 'negative';

    const div = document.createElement('div');
    div.className = `ticker-item ${status}`;
    div.innerHTML = `
      <span>${asset.symbol}</span>
      <span>$${curPrice.toFixed(2)}</span>
      <span>(${sign}${change}%)</span>
    `;
    track.appendChild(div);
  });

  // Clone track to simulate continuous loop scrolling
  const clones = track.cloneNode(true);
  track.parentElement.appendChild(clones);
}

// Portfolio Screen computations
function updatePortfolioDashboard() {
  const tbody = document.getElementById('portfolio-tbody');
  if (!tbody) return;

  tbody.innerHTML = '';
  let investedVal = 0;

  Object.keys(currentUser.portfolio).forEach(symbol => {
    const qty = currentUser.portfolio[symbol];
    if (qty <= 0) return;

    const asset = assets.find(a => a.symbol === symbol) || assets[0];
    const prices = historicalData[symbol] || [0];
    const currentPrice = prices[prices.length - 1];
    
    const avgBuyingPrice = currentUser.avgPurchasePrices[symbol] || currentPrice;
    const valuation = qty * currentPrice;
    investedVal += valuation;

    const profit = valuation - (qty * avgBuyingPrice);
    const profitPct = ((profit / (qty * avgBuyingPrice)) * 100).toFixed(1);
    const profitClass = profit >= 0 ? 'positive' : 'negative';
    const sign = profit >= 0 ? '+' : '';

    const row = document.createElement('tr');
    row.innerHTML = `
      <td class="txt-bold">${asset.symbol} - ${asset.name}</td>
      <td>${qty} units</td>
      <td>$${avgBuyingPrice.toFixed(2)}</td>
      <td class="txt-bold">$${valuation.toFixed(2)}</td>
      <td class="${profitClass} txt-bold">${sign}$${profit.toFixed(2)} (${sign}${profitPct}%)</td>
      <td>
        <button class="btn btn-outline btn-mini btn-sell-row" data-sym="${asset.symbol}">Liquidate All</button>
      </td>
    `;

    row.querySelector('.btn-sell-row').addEventListener('click', () => {
      executeSellOrder(asset.symbol, qty);
    });

    tbody.appendChild(row);
  });

  const netWorth = currentUser.balance + investedVal;
  const initialCapital = 10000;
  const totalProfitPct = (((netWorth - initialCapital) / initialCapital) * 100).toFixed(2);
  const signNet = (netWorth - initialCapital) >= 0 ? '+' : '';
  const classNet = (netWorth - initialCapital) >= 0 ? 'positive' : 'negative';

  document.getElementById('user-balance-header').innerText = `$${currentUser.balance.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  document.getElementById('portfolio-net-worth').innerText = `$${netWorth.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  document.getElementById('portfolio-invested-val').innerText = `$${investedVal.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  
  const perfEl = document.getElementById('portfolio-profit-pct');
  perfEl.innerText = `${signNet}${totalProfitPct}%`;
  perfEl.className = `stat-value ${classNet}`;

  // Log Entries Timeline
  const historyList = document.getElementById('transaction-history-list');
  if (historyList) {
    historyList.innerHTML = '';
    const items = [...currentUser.history].reverse().slice(0, 5);
    
    if (items.length === 0) {
      historyList.innerHTML = `<span class="panel-desc">No executions completed.</span>`;
    } else {
      items.forEach(log => {
        const div = document.createElement('div');
        div.className = 'history-item';
        div.innerHTML = `
          <div>
            <span class="history-asset">${log.type.toUpperCase()} ${log.shares} shares of ${log.symbol}</span>
            <p class="history-meta">Execution at $${log.price.toFixed(2)} per share on ${log.date}</p>
          </div>
          <span class="history-cost txt-bold" style="color: ${log.type === 'buy' ? 'var(--color-red)' : 'var(--color-green)'}">
            ${log.type === 'buy' ? '-' : '+'}$${(log.shares * log.price).toFixed(2)}
          </span>
        `;
        historyList.appendChild(div);
      });
    }
  }
}

// Live breaking news events simulator
function triggerLiveNewsSimulation() {
  const feed = document.getElementById('news-events-feed');
  if (!feed) return;

  const randAsset = assets[Math.floor(Math.random() * assets.length)];
  const randHeadline = newsHeadlines[Math.floor(Math.random() * newsHeadlines.length)];

  // Adjust in-memory pricing tracking matching news sentiment directional vector
  const prices = historicalData[randAsset.symbol] || [0];
  const lastIndex = prices.length - 1;
  prices[lastIndex] = parseFloat((prices[lastIndex] * (1 + randHeadline.impact)).toFixed(2));

  // Add breaking alert text entry to console feed
  const div = document.createElement('div');
  div.className = 'news-item';
  div.innerHTML = `
    <span class="news-meta ${randHeadline.dir === 'up' ? 'positive' : 'negative'}">
      ${randHeadline.dir === 'up' ? '🟢 BREAKING BULLISH' : '🔴 BREAKING BEARISH'} • ${randAsset.symbol}
    </span>
    <p class="news-desc"><strong>${randAsset.name}</strong> ${randHeadline.text}</p>
  `;
  feed.prepend(div);

  // Update real time metrics
  if (currentTab === 'portfolio') updatePortfolioDashboard();
  if (currentTab === 'market') updateMarketTradingDashboard();
  startLiveTickerRibbon();
}

// Trading executions engine
function executeBuyOrder(symbol, quantity) {
  const prices = historicalData[symbol] || [0];
  const unitPrice = prices[prices.length - 1];
  const totalCost = unitPrice * quantity;

  if (quantity <= 0 || isNaN(quantity)) return;

  if (currentUser.balance < totalCost) {
    displayTerminalAlert("Insufficient account liquidity balance.", true);
    return;
  }

  currentUser.balance = parseFloat((currentUser.balance - totalCost).toFixed(2));
  
  const curQty = currentUser.portfolio[symbol] || 0;
  const curAvg = currentUser.avgPurchasePrices[symbol] || 0;
  
  const newQty = curQty + quantity;
  const newAvg = ((curQty * curAvg) + totalCost) / newQty;
  
  currentUser.portfolio[symbol] = newQty;
  currentUser.avgPurchasePrices[symbol] = parseFloat(newAvg.toFixed(2));

  currentUser.history.push({
    symbol,
    type: 'buy',
    shares: quantity,
    price: unitPrice,
    date: new Date().toLocaleTimeString()
  });

  saveActiveSession();
  updatePortfolioDashboard();
  displayTerminalAlert(`Successfully bought ${quantity} shares of ${symbol}!`, false);
  updateMarketTradingDashboard();
}

function executeSellOrder(symbol, quantity) {
  const currentQty = currentUser.portfolio[symbol] || 0;
  if (quantity <= 0 || isNaN(quantity)) return;

  if (currentQty < quantity) {
    displayTerminalAlert("Insufficient owned volume to liquidate.", true);
    return;
  }

  const prices = historicalData[symbol] || [0];
  const unitPrice = prices[prices.length - 1];
  const totalProceeds = unitPrice * quantity;

  currentUser.balance = parseFloat((currentUser.balance + totalProceeds).toFixed(2));
  currentUser.portfolio[symbol] = currentQty - quantity;

  currentUser.history.push({
    symbol,
    type: 'sell',
    shares: quantity,
    price: unitPrice,
    date: new Date().toLocaleTimeString()
  });

  saveActiveSession();
  updatePortfolioDashboard();
  displayTerminalAlert(`Successfully sold ${quantity} shares of ${symbol}!`, false);
  updateMarketTradingDashboard();
}

function displayTerminalAlert(msg, isErr) {
  const box = document.getElementById('trade-status-msg');
  if (!box) return;

  box.innerText = msg;
  box.style.display = 'block';
  box.style.background = isErr ? 'rgba(244,63,94,0.1)' : 'rgba(16,185,129,0.1)';
  box.style.color = isErr ? 'var(--color-red)' : 'var(--color-green)';
  box.style.borderColor = isErr ? 'var(--color-red)' : 'var(--color-green)';

  setTimeout(() => { box.style.display = 'none'; }, 3500);
}

// Market Trading Tabs components
function updateMarketTradingDashboard() {
  const container = document.getElementById('market-assets-grid');
  if (!container) return;

  container.innerHTML = '';
  assets.forEach(asset => {
    const prices = historicalData[asset.symbol] || [];
    const curPrice = prices[prices.length - 1] || 0;
    const initialPrice = prices[0] || 0;
    const change = (((curPrice - initialPrice) / initialPrice) * 100).toFixed(1);
    const sign = change >= 0 ? '+' : '';
    const status = change >= 0 ? 'positive' : 'negative';

    const card = document.createElement('div');
    card.className = `asset-card ${selectedAsset.symbol === asset.symbol ? 'active' : ''}`;
    card.innerHTML = `
      <div class="asset-info">
        <span class="asset-sym">${asset.symbol}</span>
        <span class="asset-lbl">${asset.name}</span>
      </div>
      <div class="asset-pricing">
        <span class="asset-val">$${curPrice.toFixed(2)}</span>
        <span class="asset-change ${status}">${sign}${change}%</span>
      </div>
    `;

    card.addEventListener('click', () => {
      selectedAsset = asset;
      document.querySelectorAll('#market-assets-grid .asset-card').forEach(c => c.classList.remove('active'));
      card.classList.add('active');
      renderInteractiveTradeDeskWorkspace();
    });

    container.appendChild(card);
  });

  renderInteractiveTradeDeskWorkspace();
}

function renderInteractiveTradeDeskWorkspace() {
  document.getElementById('market-selected-title').innerText = `${selectedAsset.symbol} Market Data`;
  document.getElementById('market-selected-desc').innerText = `Real-time 5Y trajectory charts for ${selectedAsset.name}.`;
  
  const prices = historicalData[selectedAsset.symbol] || [];
  const curPrice = prices[prices.length - 1] || 0;

  document.getElementById('trade-owned-shares').innerText = `${currentUser.portfolio[selectedAsset.symbol] || 0} units`;
  document.getElementById('trade-unit-price').innerText = `$${curPrice.toFixed(2)}`;

  const bOn = document.getElementById('chk-bollinger-bands').checked;
  drawResponsiveCanvasChart('market-chart', prices, null, bOn);
}

// Predictive AI features
function initializeAIStudioTab() {
  const select = document.getElementById('ai-company-select');
  if (!select) return;

  select.innerHTML = '';
  assets.forEach(asset => {
    const opt = document.createElement('option');
    opt.value = asset.symbol;
    opt.innerText = `${asset.symbol} - ${asset.name}`;
    if (asset.symbol === selectedAsset.symbol) opt.selected = true;
    select.appendChild(opt);
  });

  document.getElementById('ai-horizon-slider').addEventListener('input', (e) => {
    document.getElementById('ai-horizon-val').innerText = `${e.target.value} Days Horizon`;
  });
  document.getElementById('ai-hyper-slider').addEventListener('input', (e) => {
    document.getElementById('ai-hyper-val').innerText = `${e.target.value}% Dispersion`;
  });

  document.getElementById('btn-ai-predict').addEventListener('click', runModelForecastSimulationUI);
}

function runModelForecastSimulationUI() {
  const select = document.getElementById('ai-company-select');
  if (!select) return;

  const sym = select.value;
  const model = document.getElementById('ai-model-select').value;
  const horizon = parseInt(document.getElementById('ai-horizon-slider').value);
  const factor = parseInt(document.getElementById('ai-hyper-slider').value);

  const raw = historicalData[sym] || [];
  const forecastSet = generateForecastPath(sym, horizon, model, factor);

  // Computing indicators
  const metrics = calculateTechnicalMetrics(sym);
  document.getElementById('ai-stat-rsi').innerText = metrics.rsi;
  document.getElementById('ai-stat-macd').innerText = `${metrics.macd >= 0 ? '+' : ''}${metrics.macd}`;
  document.getElementById('ai-stat-ema').innerText = `$${metrics.ema}`;

  let consensus = 'HOLD';
  if (metrics.rsi < 45 || metrics.macd > 0.4) consensus = 'BUY';
  if (metrics.rsi > 65 || metrics.macd < -0.4) consensus = 'SELL';

  const consEl = document.getElementById('consensus-signal-label');
  consEl.innerText = consensus;
  consEl.className = `gauge-value ${consensus.toLowerCase()}`;

  document.getElementById('ai-chart-title').innerText = `${sym} Wave Path Prediction`;
  drawResponsiveCanvasChart('ai-chart', raw, forecastSet);
}

// Main operational tabs controller
function navigateToTab(tabId) {
  currentTab = tabId;

  document.querySelectorAll('.nav-btn').forEach(btn => {
    if (btn.getAttribute('data-tab') === tabId) btn.classList.add('active');
    else btn.classList.remove('active');
  });

  document.querySelectorAll('.tab-pane').forEach(pane => {
    if (pane.id === `${tabId}-tab`) pane.classList.add('active');
    else pane.classList.remove('active');
  });

  const headers = {
    portfolio: 'Terminal Portfolio Analytics',
    market: 'Execution Trade Desk',
    'ai-studio': 'Time-Series Prediction Lab'
  };
  document.getElementById('page-title').innerText = headers[tabId] || 'StockWise Platform';

  if (tabId === 'portfolio') {
    updatePortfolioDashboard();
  } else if (tabId === 'market') {
    updateMarketTradingDashboard();
  } else if (tabId === 'ai-studio') {
    initializeAIStudioTab();
    runModelForecastSimulationUI();
  }
}

// Authentication Session control logic
function loadActiveAppSession(userData) {
  currentUser = userData;
  localStorage.setItem('SW_currentUser', JSON.stringify(currentUser));

  const exists = users.find(u => u.email === userData.email);
  if (!exists) {
    users.push(userData);
    localStorage.setItem('SW_users', JSON.stringify(users));
  }

  document.getElementById('auth-portal').style.display = 'none';
  document.getElementById('app-dashboard').style.display = 'flex';

  document.getElementById('current-user-avatar').innerText = currentUser.name.charAt(0).toUpperCase();
  document.getElementById('current-user-name').innerText = currentUser.name;

  generateHistoricalDataset();
  startLiveTickerRibbon();
  navigateToTab('portfolio');
}

function handleAuthSubmitForm(e) {
  e.preventDefault();
  const fullname = document.getElementById('auth-fullname').value.trim();
  const email = document.getElementById('auth-email').value.trim().toLowerCase();
  const pass = document.getElementById('auth-password').value.trim();

  const isSignUp = document.getElementById('btn-toggle-signup').classList.contains('active');

  if (isSignUp) {
    const exists = users.find(u => u.email === email);
    if (exists) {
      alert("An account with this email exists. Please use log in.");
      return;
    }

    const newUser = {
      name: fullname || 'Guest Analyst',
      email: email,
      password: pass,
      balance: 10000.0,
      portfolio: {},
      avgPurchasePrices: {},
      history: []
    };
    loadActiveAppSession(newUser);
  } else {
    const match = users.find(u => u.email === email && u.password === pass);
    if (!match) {
      alert("Invalid email or password mismatch. Please try again.");
      return;
    }
    loadActiveAppSession(match);
  }
}

function switchAuthMode(mode) {
  const grpFullname = document.getElementById('group-fullname');
  const btnSubmit = document.getElementById('btn-auth-submit');
  const sub = document.getElementById('auth-subtitle');

  document.getElementById('btn-toggle-signin').classList.remove('active');
  document.getElementById('btn-toggle-signup').classList.remove('active');

  if (mode === 'signup') {
    document.getElementById('btn-toggle-signup').classList.add('active');
    grpFullname.style.display = 'flex';
    btnSubmit.innerText = 'Register Profile';
    sub.innerText = 'Sign up to configure your profile.';
  } else {
    document.getElementById('btn-toggle-signin').classList.add('active');
    grpFullname.style.display = 'none';
    btnSubmit.innerText = 'Launch Terminal';
    sub.innerText = 'Welcome back. Enter your secret credentials.';
  }
}

// Master Operational Bootstrap initialization
function bootstrap() {
  document.getElementById('btn-toggle-signin').addEventListener('click', () => switchAuthMode('signin'));
  document.getElementById('btn-toggle-signup').addEventListener('click', () => switchAuthMode('signup'));
  document.getElementById('form-auth').addEventListener('submit', handleAuthSubmitForm);

  document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      navigateToTab(btn.getAttribute('data-tab'));
    });
  });

  document.getElementById('chk-bollinger-bands').addEventListener('change', () => {
    renderInteractiveTradeDeskWorkspace();
  });

  document.getElementById('btn-market-buy').addEventListener('click', () => {
    const qty = parseInt(document.getElementById('trade-shares-qty').value);
    executeBuyOrder(selectedAsset.symbol, qty);
  });

  document.getElementById('btn-market-sell').addEventListener('click', () => {
    const qty = parseInt(document.getElementById('trade-shares-qty').value);
    executeSellOrder(selectedAsset.symbol, qty);
  });

  document.getElementById('btn-trigger-news').addEventListener('click', () => {
    triggerLiveNewsSimulation();
  });

  document.getElementById('btn-logout').addEventListener('click', () => {
    currentUser = null;
    localStorage.removeItem('SW_currentUser');
    document.getElementById('app-dashboard').style.display = 'none';
    document.getElementById('auth-portal').style.display = 'flex';
    switchAuthMode('signin');
  });

  window.addEventListener('resize', () => {
    if (currentTab === 'market') renderInteractiveTradeDeskWorkspace();
    if (currentTab === 'ai-studio') runModelForecastSimulationUI();
  });

  if (currentUser) {
    loadActiveAppSession(currentUser);
  }
}

bootstrap();
