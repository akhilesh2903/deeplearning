import React from 'react';

export default function Navbar({ theme, onToggleTheme, systemHealth, clock }) {
  return (
    <nav className="main-navbar">
      <div className="nav-container">
        <a href="#" className="nav-brand">
          <img
            src="/static/logo.jpg"
            alt="Logo"
            className="nav-brand-logo"
            onError={(e) => {
              e.target.src = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI0NSIgaGVpZ2h0PSI0NSI+PGNpcmNsZSBjeD0iMjIuNSIgY3k9IjIyLjUiIHI9IjIyLjUiIGZpbGw9IiMwMDE4MjYiLz48dGV4dCB4PSI1MCUiIHk9IjUwJSIgZmlsbD0iIzAwYjRkOCIgZm9udC1zaXplPSIyMCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZHk9Ii4zZW0iPuKcljwvdGV4dD48L3N2Zz4=";
            }}
          />
          <span className="nav-brand-text">
            Deep Learning-Based<br/>
            <small>Fetal Ultrasound Analysis (React)</small>
          </span>
        </a>
        <div className="nav-links">
          <a href="#home" className="nav-link">Home</a>
          <a href="#about" className="nav-link">About</a>
          <a href="#how-it-works" className="nav-link">How It Works</a>
          <a href="#analysis-tool" className="nav-link">Analysis Tool</a>
          <button
            className="theme-toggle-btn"
            onClick={onToggleTheme}
            title="Toggle Light/Dark Theme"
            aria-label="Toggle Theme"
          >
            <i className={`fas ${theme === 'light' ? 'fa-moon' : 'fa-sun'}`}></i>
          </button>
          <a href="#analysis-tool" className="nav-btn">Start Analysis</a>
        </div>
      </div>
    </nav>
  );
}
