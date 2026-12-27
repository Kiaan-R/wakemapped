/* One place for every number the site states about the model. Pages fill any element
   marked data-fact="name" from here, so a number can only be wrong in one place.
   Source: county-wide evaluation run on Nov 22, 2026 (research.html, evaluation/county-results.md). */
window.WM_FACTS = {
  segments: 74148,        // street segments ranked
  crashes: 6521,          // NCDOT pedestrian and bike crashes, 2007 to 2025
  testSegments: 976,      // segments with a new crash in 2023 to 2025
  auc: 0.81,              // road-features model, forecasting test
  aucCI: '0.801 to 0.828',
  top10share: 49,         // % of new crashes in the riskiest 10% of streets
  speedTop10: 20,         // same, ranking by posted speed limit alone
  noHistoryAuc: 0.77,     // streets with no prior crash
  evalDate: 'Nov 22, 2026',
  crashYears: '2007 to 2025'
};
(function () {
  function fill() {
    var f = window.WM_FACTS, els = document.querySelectorAll('[data-fact]');
    for (var i = 0; i < els.length; i++) {
      var v = f[els[i].getAttribute('data-fact')];
      if (v === undefined) continue;
      els[i].textContent = typeof v === 'number' && v >= 1000 ? v.toLocaleString('en-US') : v;
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', fill); else fill();
})();
