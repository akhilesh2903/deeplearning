import React, { useState, useEffect, useRef } from 'react';
import Navbar from './components/Navbar.jsx';
import Hero from './components/Hero.jsx';
import BiometryTable from './components/BiometryTable.jsx';
import VisualizationsGrid from './components/VisualizationsGrid.jsx';

const MONTH_REFERENCE_DATA = {
  1: { month_str: 'Month 1 (Weeks 1 – 4)', FL: { min: 0.0, max: 0.0, unit: 'mm' }, HC: { min: 0.0, max: 0.0, unit: 'mm' }, BPD: { min: 0.0, max: 0.0, unit: 'mm' }, measurable: false },
  2: { month_str: 'Month 2 (Weeks 5 – 8)', FL: { min: 0.0, max: 0.0, unit: 'mm' }, HC: { min: 0.0, max: 0.0, unit: 'mm' }, BPD: { min: 0.0, max: 0.0, unit: 'mm' }, measurable: false },
  3: { month_str: 'Month 3 (Weeks 9 – 13)', FL: { min: 5.0, max: 12.0, unit: 'mm' }, HC: { min: 45.0, max: 85.0, unit: 'mm' }, BPD: { min: 12.0, max: 24.0, unit: 'mm' }, measurable: true },
  4: { month_str: 'Month 4 (Weeks 14 – 17)', FL: { min: 14.0, max: 25.0, unit: 'mm' }, HC: { min: 95.0, max: 145.0, unit: 'mm' }, BPD: { min: 26.0, max: 39.0, unit: 'mm' }, measurable: true },
  5: { month_str: 'Month 5 (Weeks 18 – 21)', FL: { min: 26.0, max: 37.0, unit: 'mm' }, HC: { min: 150.0, max: 195.0, unit: 'mm' }, BPD: { min: 40.0, max: 52.0, unit: 'mm' }, measurable: true },
  6: { month_str: 'Month 6 (Weeks 22 – 26)', FL: { min: 38.0, max: 49.0, unit: 'mm' }, HC: { min: 200.0, max: 248.0, unit: 'mm' }, BPD: { min: 53.0, max: 66.0, unit: 'mm' }, measurable: true },
  7: { month_str: 'Month 7 (Weeks 27 – 30)', FL: { min: 50.0, max: 60.0, unit: 'mm' }, HC: { min: 250.0, max: 292.0, unit: 'mm' }, BPD: { min: 67.0, max: 80.0, unit: 'mm' }, measurable: true },
  8: { month_str: 'Month 8 (Weeks 31 – 35)', FL: { min: 61.0, max: 70.0, unit: 'mm' }, HC: { min: 293.0, max: 325.0, unit: 'mm' }, BPD: { min: 81.0, max: 90.0, unit: 'mm' }, measurable: true },
  9: { month_str: 'Month 9 (Weeks 36 – 40)', FL: { min: 71.0, max: 80.0, unit: 'mm' }, HC: { min: 326.0, max: 350.0, unit: 'mm' }, BPD: { min: 91.0, max: 100.0, unit: 'mm' }, measurable: true },
};

export default function App() {
  const [theme, setTheme] = useState('dark');
  const [clock, setClock] = useState('');
  const [systemHealth, setSystemHealth] = useState({ online: true, text: 'System Operational' });

  const [patientName, setPatientName] = useState('');
  const [patientPhone, setPatientPhone] = useState('');
  const [pregnancyMonth, setPregnancyMonth] = useState('');
  const [monthRefData, setMonthRefData] = useState(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [fileMeta, setFileMeta] = useState(null);
  const [uploadError, setUploadError] = useState('');

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [progressStage, setProgressStage] = useState(1);
  const [progressPct, setProgressPct] = useState(0);
  const [diagnosisResult, setDiagnosisResult] = useState(null);
  const [activeTab, setActiveTab] = useState('analysis');
  const [lightboxImage, setLightboxImage] = useState(null);

  const fileInputRef = useRef(null);

  useEffect(() => {
    const updateClock = () => {
      const now = new Date();
      const pad = n => String(n).padStart(2, '0');
      setClock(`${pad(now.getDate())}/${pad(now.getMonth()+1)}/${now.getFullYear()} ${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`);
    };
    updateClock();
    const interval = setInterval(updateClock, 1000);
    return () => clearInterval(interval);
  }, []);

  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    setTheme(next);
    document.body.classList.toggle('light-theme', next === 'light');
  };

  const handleMonthChange = (e) => {
    const val = e.target.value;
    setPregnancyMonth(val);
    if (!val) { setMonthRefData(null); return; }
    const num = parseInt(val);
    if (MONTH_REFERENCE_DATA[num]) {
      setMonthRefData(MONTH_REFERENCE_DATA[num]);
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const allowed = ['jpg', 'jpeg', 'png', 'dcm'];
    const ext = file.name.split('.').pop().toLowerCase();
    if (!allowed.includes(ext)) {
      setUploadError(`Unsupported file format (.${ext}). Only PNG, JPEG, and DICOM (.dcm) scans are supported.`);
      return;
    }
    setUploadError('');
    setSelectedFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    setFileMeta({
      name: file.name,
      size: `${(file.size / 1024).toFixed(1)} KB`,
      type: ext.toUpperCase()
    });
  };

  const handleAnalyze = async () => {
    if (!patientName.trim() || !patientPhone.trim() || !selectedFile) {
      setUploadError("Please provide Patient Name, Phone Number, and Ultrasound Scan.");
      return;
    }

    setUploadError('');
    setIsAnalyzing(true);
    setProgressStage(1);
    setProgressPct(20);

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('patient_name', patientName.trim());
    formData.append('patient_phone', patientPhone.trim());
    if (pregnancyMonth) formData.append('pregnancy_month', pregnancyMonth);

    try {
      const res = await fetch('/api/diagnose', { method: 'POST', body: formData });
      if (!res.ok) throw new Error(`HTTP error ${res.status}`);
      const data = await res.json();
      if (data.status === 'success' && data.diagnosis) {
        setDiagnosisResult(data);
      } else {
        throw new Error(data.error || 'Diagnosis failed');
      }
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const diag = diagnosisResult?.diagnosis;
  const biometry = diag?.fetal_biometry;
  const isNormal = biometry ? biometry.is_normal : true;

  return (
    <div className="app-wrapper">
      <Navbar theme={theme} onToggleTheme={toggleTheme} systemHealth={systemHealth} clock={clock} />
      <Hero />

      <div className="container" id="analysis-tool" style={{ padding: '2rem 1rem' }}>
        {/* Upload Form */}
        {!diagnosisResult && (
          <div className="glass-card upload-section" style={{ padding: '2rem' }}>
            <div className="section-label"><i className="fas fa-upload"></i> Step 1</div>
            <div className="section-title">Patient Intake & Ultrasound Analysis</div>

            <div className="form-row">
              <div className="form-group">
                <label className="form-label">Patient Name *</label>
                <input
                  type="text"
                  className="form-input"
                  placeholder="e.g. Priya Sharma"
                  value={patientName}
                  onChange={e => setPatientName(e.target.value)}
                />
              </div>
              <div className="form-group">
                <label className="form-label">Phone Number *</label>
                <input
                  type="tel"
                  className="form-input"
                  placeholder="e.g. 9876543210"
                  value={patientPhone}
                  onChange={e => setPatientPhone(e.target.value)}
                />
              </div>
            </div>

            <div className="form-row" style={{ marginTop: '1rem' }}>
              <div className="form-group" style={{ flex: 1 }}>
                <label className="form-label">Pregnancy Month (Optional)</label>
                <select className="form-input" value={pregnancyMonth} onChange={handleMonthChange}>
                  <option value="">-- Optional: Select Month (1 to 9 if known) --</option>
                  {[1, 2, 3, 4, 5, 6, 7, 8, 9].map(m => (
                    <option key={m} value={m}>Month {m}</option>
                  ))}
                </select>
              </div>
            </div>

            {monthRefData && monthRefData.measurable && (
              <div style={{ marginTop: '1rem', background: 'rgba(0,180,216,0.1)', padding: '1rem', borderRadius: '10px' }}>
                <div style={{ color: 'var(--cyan-400)', fontWeight: 700, marginBottom: '0.5rem' }}>
                  Expected Ranges for {monthRefData.month_str}
                </div>
                <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
                  <div>FL: <strong>{monthRefData.FL.min} - {monthRefData.FL.max} mm</strong></div>
                  <div>HC: <strong>{monthRefData.HC.min} - {monthRefData.HC.max} mm</strong></div>
                  <div>BPD: <strong>{monthRefData.BPD.min} - {monthRefData.BPD.max} mm</strong></div>
                </div>
              </div>
            )}

            <div
              className="upload-zone"
              onClick={() => fileInputRef.current?.click()}
              style={{ marginTop: '1.5rem', cursor: 'pointer' }}
            >
              <i className="fas fa-cloud-upload-alt" style={{ fontSize: '3rem', color: 'var(--teal-400)' }}></i>
              <h4>Upload Ultrasound Image</h4>
              <p>Supports PNG, JPEG, DICOM</p>
              <input type="file" ref={fileInputRef} onChange={handleFileChange} style={{ display: 'none' }} />
            </div>

            {previewUrl && (
              <div className="preview-container visible" style={{ marginTop: '1rem' }}>
                <img src={previewUrl} alt="Preview" className="preview-img" />
                <div className="preview-info">
                  <div><strong>{fileMeta?.name}</strong></div>
                  <div>{fileMeta?.size}</div>
                </div>
              </div>
            )}

            {uploadError && (
              <div className="alert alert-error" style={{ marginTop: '1rem' }}>
                ⛔ {uploadError}
              </div>
            )}

            <div style={{ textAlign: 'center', marginTop: '1.5rem' }}>
              <button
                className="btn btn-primary"
                onClick={handleAnalyze}
                disabled={isAnalyzing || !selectedFile || !patientName.trim() || !patientPhone.trim()}
              >
                <i className="fas fa-brain"></i> {isAnalyzing ? 'Analyzing...' : 'Analyze Ultrasound Image'}
              </button>
            </div>
          </div>
        )}

        {/* Results Dashboard */}
        {diagnosisResult && (
          <div className="glass-card" style={{ padding: '2rem' }}>
            <div className={`growth-status-banner ${isNormal ? 'growth-status-normal' : 'growth-status-abnormal'}`}>
              <div className="status-title">
                Fetal Growth Status: {biometry?.overall_status || (isNormal ? 'NORMAL' : 'ABNORMAL')}
              </div>
              <div className="status-explanation">{biometry?.explanation}</div>
            </div>

            <BiometryTable biometry={biometry} />
            <VisualizationsGrid visualizations={diag?.visualizations} previewUrl={previewUrl} onOpenLightbox={setLightboxImage} />

            <div style={{ textAlign: 'center', marginTop: '2rem' }}>
              <button className="btn btn-secondary" onClick={() => setDiagnosisResult(null)}>
                Analyze Another Image
              </button>
            </div>
          </div>
        )}
      </div>

      {lightboxImage && (
        <div
          style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.9)', zIndex: 9999, display: 'flex', alignItems: 'center', justifyContent: 'center' }}
          onClick={() => setLightboxImage(null)}
        >
          <img src={lightboxImage.src} alt="Zoom" style={{ maxWidth: '90%', maxHeight: '90%' }} />
        </div>
      )}
    </div>
  );
}
