import React from 'react';

export default function BiometryTable({ biometry }) {
  if (!biometry) return null;

  return (
    <div style={{ marginBottom: '2.5rem', background: 'rgba(0,0,0,0.22)', border: '1px solid rgba(0,180,216,0.25)', borderRadius: '14px', padding: '1.5rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.5rem' }}>
        <h4 style={{ fontSize: '1.25rem', color: 'var(--cyan-400)', margin: 0, fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px' }}>
          <i className="fas fa-ruler-combined"></i> Fetal Measurement Analysis
        </h4>
        <span style={{ fontSize: '0.8rem', background: 'rgba(0, 180, 216, 0.15)', border: '1px solid rgba(0, 180, 216, 0.3)', color: 'var(--teal-300)', padding: '4px 12px', borderRadius: '20px', fontWeight: 600 }}>
          {biometry.has_reference_comparison ? `Reference: ${biometry.pregnancy_month_str}` : 'Morphological Assessment / Month Unspecified'}
        </span>
      </div>

      <div className="biometry-table-wrap" style={{ margin: '0 0 1.2rem' }}>
        <table className="biometry-table">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Expected Range for Month</th>
              <th>Obtained from Ultrasound</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {biometry.table && biometry.table.length > 0 ? (
              biometry.table.map((row, idx) => (
                <tr key={idx}>
                  <td style={{ fontWeight: 600 }}>{row.parameter}</td>
                  <td>{row.expected_range}</td>
                  <td style={{ fontWeight: 700, color: 'var(--teal-300)' }}>{row.obtained_value}</td>
                  <td>
                    <span className={`biometry-badge ${row.is_normal ? 'badge-normal' : 'badge-abnormal'}`}>
                      <i className={`fas ${row.is_normal ? 'fa-check' : 'fa-times'}`}></i> {row.status}
                    </span>
                  </td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan="4" style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                  Biometric extraction completed.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {biometry.comparisons && biometry.comparisons.length > 0 && (
        <div style={{ marginTop: '1.2rem' }}>
          <div style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '0.6rem' }}>
            <i className="fas fa-balance-scale"></i> Parameter Comparison Summary:
          </div>
          <div>
            {biometry.comparisons.map((c, i) => (
              <div key={i} className="comparison-item" style={{ marginBottom: '0.5rem', fontSize: '0.92rem' }}>
                <span style={{ color: c.is_normal ? 'var(--green-400)' : 'var(--red-400)', marginRight: '6px' }}>&bull;</span>
                <strong>{c.name || c.parameter}:</strong> {c.comparison_str || `${c.expected_str} → Obtained ${c.obtained_str} → ${c.status}`}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
