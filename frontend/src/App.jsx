import React, { useEffect, useState } from "react";
import axios from "axios";

const API = "http://localhost:5000/api";

const DEFAULT_FORM = {
  amount: 120, hour_of_day: 14, distance_from_home_km: 5,
  device_age_days: 300, txn_freq_24h: 2, merchant_risk_score: 0.2,
};

export default function App() {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [result, setResult] = useState(null);
  const [transactions, setTransactions] = useState([]);
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    const [t, s] = await Promise.all([axios.get(`${API}/transactions`), axios.get(`${API}/stats`)]);
    setTransactions(t.data);
    setStats(s.data);
  };

  useEffect(() => { load(); }, []);

  const submit = async (e) => {
    e.preventDefault();
    setLoading(true);
    try {
      const res = await axios.post(`${API}/score-transaction`, form);
      setResult(res.data);
      load();
    } finally {
      setLoading(false);
    }
  };

  const riskColor = { high: "#ef4444", medium: "#f59e0b", low: "#10b981" };

  return (
    <div className="app">
      <header>
        <h1>🛡️ FraudGuard</h1>
        <p>Real-time transaction fraud scoring with an ensemble ML model</p>
      </header>

      {stats && (
        <div className="stats-row">
          <div className="stat"><span>Total Scored</span><strong>{stats.total_transactions}</strong></div>
          <div className="stat"><span>Flagged</span><strong>{stats.flagged_count}</strong></div>
          <div className="stat"><span>Flag Rate</span><strong>{(stats.flagged_rate * 100).toFixed(1)}%</strong></div>
        </div>
      )}

      <div className="grid-2">
        <form onSubmit={submit} className="panel">
          <h3>Score a Transaction</h3>
          {Object.keys(DEFAULT_FORM).map((key) => (
            <label key={key}>
              {key.replace(/_/g, " ")}
              <input
                type="number" step="any" value={form[key]}
                onChange={(e) => setForm({ ...form, [key]: parseFloat(e.target.value) })}
              />
            </label>
          ))}
          <button type="submit" disabled={loading}>{loading ? "Scoring..." : "Score Transaction"}</button>

          {result && (
            <div className="result-card" style={{ borderColor: riskColor[result.risk_level] }}>
              <strong style={{ color: riskColor[result.risk_level] }}>
                {result.risk_level.toUpperCase()} RISK — {(result.fraud_probability * 100).toFixed(1)}%
              </strong>
              <p>{result.flagged ? "🚩 Flagged for review" : "✅ Looks legitimate"}</p>
            </div>
          )}
        </form>

        <div className="panel">
          <h3>Recent Transactions</h3>
          <table>
            <thead><tr><th>Amount</th><th>Fraud %</th><th>Status</th></tr></thead>
            <tbody>
              {transactions.map((t) => (
                <tr key={t.id}>
                  <td>₹{t.amount.toFixed(0)}</td>
                  <td>{(t.fraud_probability * 100).toFixed(1)}%</td>
                  <td className={t.flagged ? "flagged" : "ok"}>{t.flagged ? "Flagged" : "OK"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
