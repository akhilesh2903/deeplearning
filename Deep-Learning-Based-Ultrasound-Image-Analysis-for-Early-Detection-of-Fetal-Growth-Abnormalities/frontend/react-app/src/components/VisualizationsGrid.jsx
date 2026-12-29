import React from 'react';

export default function VisualizationsGrid({ visualizations, previewUrl, onOpenLightbox }) {
  const getApiBaseUrl = () => {
    return (typeof window !== 'undefined' && (window.location.port === '3000' || window.location.port === '5173'))
      ? `http://${window.location.hostname}:5000`
      : '';
  };

  const resolveImageUrl = (path) => {
    if (!path) return '';
    if (path.startsWith('blob:') || path.startsWith('data:') || path.startsWith('http://') || path.startsWith('https://')) {
      return path;
    }
    const base = getApiBaseUrl();
    const cleanPath = path.startsWith('/') ? path : '/' + path;
    return base ? `${base}${cleanPath}` : cleanPath;
  };

  const inputImgSrc = resolveImageUrl(
    visualizations?.original_image ||
    visualizations?.enhanced_image_path ||
    previewUrl
  );

  const gradCamSrc = resolveImageUrl(
    visualizations?.gradcam_path ||
    visualizations?.gradcam_heatmap ||
    visualizations?.gradcam ||
    ''
  );

  const segSrc = resolveImageUrl(
    visualizations?.segmentation_path ||
    visualizations?.segmentation_overlay ||
    visualizations?.segmentation ||
    ''
  );

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1.5rem', marginBottom: '3rem' }}>
      {/* 1. Input Image */}
      <div
        style={{ textAlign: 'center', background: 'rgba(0,0,0,0.2)', padding: '1rem', borderRadius: '12px', border: '1px solid rgba(255,255,255,0.05)', cursor: 'zoom-in' }}
        onClick={() => onOpenLightbox({ src: inputImgSrc || previewUrl, title: 'Inputted Ultrasound Image' })}
      >
        <div style={{ fontSize: '0.9rem', color: 'var(--teal-400)', marginBottom: '0.8rem', fontWeight: 600, textTransform: 'uppercase' }}>
          🖼️ INPUTTED IMAGE
        </div>
        <img
          src={inputImgSrc || previewUrl}
          alt="Input Image"
          onError={(e) => {
            if (previewUrl && e.target.src !== previewUrl) {
              e.target.src = previewUrl;
            }
          }}
          style={{ width: '100%', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.1)', boxShadow: '0 4px 15px rgba(0,0,0,0.2)' }}
        />
      </div>

      {/* 2. Grad-CAM Image */}
      <div
        style={{ textAlign: 'center', background: 'rgba(0,0,0,0.2)', padding: '1rem', borderRadius: '12px', border: '1px solid rgba(255,255,255,0.05)', cursor: 'zoom-in' }}
        onClick={() => onOpenLightbox({ src: gradCamSrc, title: 'Grad-CAM Attention Heatmap' })}
      >
        <div style={{ fontSize: '0.9rem', color: '#ff5252', marginBottom: '0.8rem', fontWeight: 600, textTransform: 'uppercase' }}>
          🧠 GRAD-CAM IMAGE
        </div>
        <img
          src={gradCamSrc}
          alt="Grad-CAM Image"
          onError={(e) => {
            if (!e.target.dataset.retried) {
              e.target.dataset.retried = 'true';
              const fallback = visualizations?.gradcam_path || visualizations?.gradcam_heatmap;
              if (fallback) {
                e.target.src = `http://${window.location.hostname}:5000${fallback.startsWith('/') ? '' : '/'}${fallback}`;
              }
            }
          }}
          style={{ width: '100%', borderRadius: '8px', border: '1px solid rgba(255,82,82,0.4)', boxShadow: '0 4px 15px rgba(255,82,82,0.2)' }}
        />
      </div>

      {/* 3. Segmented Image */}
      <div
        style={{ textAlign: 'center', background: 'rgba(0,0,0,0.2)', padding: '1rem', borderRadius: '12px', border: '1px solid rgba(255,255,255,0.05)', cursor: 'zoom-in' }}
        onClick={() => onOpenLightbox({ src: segSrc, title: 'Clinical Biometry Segmentation & Calipers' })}
      >
        <div style={{ fontSize: '0.9rem', color: 'var(--cyan-400)', marginBottom: '0.8rem', fontWeight: 600, textTransform: 'uppercase' }}>
          🎯 SEGMENTED IMAGE
        </div>
        <img
          src={segSrc}
          alt="Segmented Image"
          onError={(e) => {
            if (!e.target.dataset.retried) {
              e.target.dataset.retried = 'true';
              const fallback = visualizations?.segmentation_path || visualizations?.segmentation_overlay;
              if (fallback) {
                e.target.src = `http://${window.location.hostname}:5000${fallback.startsWith('/') ? '' : '/'}${fallback}`;
              }
            }
          }}
          style={{ width: '100%', borderRadius: '8px', border: '1px solid rgba(0,180,216,0.4)', boxShadow: '0 4px 15px rgba(0,180,216,0.2)' }}
        />
      </div>
    </div>
  );
}
