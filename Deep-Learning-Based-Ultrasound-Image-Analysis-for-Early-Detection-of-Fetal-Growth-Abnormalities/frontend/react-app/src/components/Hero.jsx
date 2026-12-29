import React from 'react';

export default function Hero() {
  return (
    <section className="hero-section" id="home" style={{ backgroundImage: 'radial-gradient(rgba(0, 180, 216, 0.05) 1px, transparent 1px)', backgroundSize: '30px 30px' }}>
      <div className="hero-container">
        <div className="hero-content">
          <div className="hero-badge">AI-Powered Deep Learning (React UI)</div>
          <h1 className="hero-title">Early Detection of<br/>Fetal Growth<br/>Abnormalities</h1>
          <p className="hero-desc" style={{ color: 'var(--text-primary)', fontWeight: 400 }}>
            An AI-powered clinical system for analyzing fetal ultrasound images and supporting early identification of growth abnormalities with biometry (FL, HC, BPD) and explainable Grad-CAM.
          </p>
          <div className="hero-actions">
            <a href="#analysis-tool" className="btn btn-primary hero-primary-btn">
              Start Analysis <i className="fas fa-arrow-right"></i>
            </a>
            <a href="#how-it-works" className="hero-secondary-btn">
              How It Works &rarr;
            </a>
          </div>
          <div className="hero-trust-indicators">
            <div className="trust-item"><i className="fas fa-brain"></i> Deep Learning</div>
            <div className="trust-item"><i className="fas fa-microscope"></i> Medical Imaging</div>
            <div className="trust-item"><i className="fas fa-chart-pie"></i> Biometric Analysis</div>
            <div className="trust-item"><i className="fas fa-lock"></i> Clinical Decisions</div>
          </div>
        </div>
        <div className="hero-image-wrapper">
          <img src="/static/hero_bg_medical.jpg" alt="Medical Fetal Ultrasound AI Analysis" />
        </div>
      </div>
    </section>
  );
}
