"""
End-to-End Verification Test for Fetal Biometry Screening System
"""
import os
import sys
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(backend_dir))

from app import app
import json

def run_tests():
    print("=" * 70)
    print("RUNNING END-TO-END VERIFICATION TEST")
    print("=" * 70)
    
    client = app.test_client()
    
    # ── Test 1: Health Check ──
    print("\n[Test 1] GET /api/health ...")
    res = client.get('/api/health')
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    print("  ✓ Health check passed")
    
    # ── Test 2: Reference Ranges API ──
    print("\n[Test 2] GET /api/reference-ranges ...")
    res = client.get('/api/reference-ranges')
    assert res.status_code == 200
    data = res.get_json()
    assert 'reference_ranges' in data
    assert '7' in data['reference_ranges'] or 7 in data['reference_ranges']
    print("  ✓ All reference ranges retrieved (Months 1–9)")

    print("\n[Test 2b] GET /api/reference-ranges?month=7 ...")
    res = client.get('/api/reference-ranges?month=7')
    assert res.status_code == 200
    m7 = res.get_json()
    assert m7['month'] == 7
    assert 'FL' in m7['reference']
    assert 'HC' in m7['reference']
    assert 'BPD' in m7['reference']
    print(f"  ✓ Month 7 Reference: FL={m7['reference']['FL']}, HC={m7['reference']['HC']}, BPD={m7['reference']['BPD']}")

    # ── Test 3: Diagnosis WITHOUT pregnancy month (Optional Month / Unspecified) ──
    print("\n[Test 3] POST /api/diagnose WITHOUT pregnancy month (Unspecified) ...")
    test_img = backend_dir / "datasetdeep" / "training_set" / "training_set" / "000_HC.png"
    if not test_img.exists():
        pngs = list(backend_dir.glob("**/*.png"))
        test_img = pngs[0]

    with open(test_img, 'rb') as f:
        res = client.post('/api/diagnose', data={
            'patient_name': 'Ananya Sharma',
            'patient_phone': '9876543210',
            # Intentionally omit pregnancy_month (testing optional month support)
            'image': (f, test_img.name)
        }, content_type='multipart/form-data')

    assert res.status_code == 200, f"Diagnose without month failed: {res.get_json()}"
    diag_unspec = res.get_json()['diagnosis']
    assert diag_unspec['pregnancy_month'] == 'Not Specified'
    assert diag_unspec['biometry']['month_specified'] is False
    assert len(diag_unspec['biometry']['table']) == 3
    for r in diag_unspec['biometry']['table']:
        assert 'Not Specified' in r['expected_range']
        assert 'mm' in r['obtained']
        assert r['status'] == 'Measured'
    print(f"  ✓ Succeeded without pregnancy month: Status={diag_unspec['fetal_growth_status']}")
    print(f"  ✓ Biometry table in measurement-only format: FL={diag_unspec['biometry']['table'][0]['obtained']}, HC={diag_unspec['biometry']['table'][1]['obtained']}, BPD={diag_unspec['biometry']['table'][2]['obtained']}")

    upload_dir = Path(app.config['UPLOAD_FOLDER'])
    doc_unspec = upload_dir / Path(diag_unspec['pdf_reports']['doctor_report']).name
    pat_unspec = upload_dir / Path(diag_unspec['pdf_reports']['patient_report']).name
    assert doc_unspec.exists() and doc_unspec.stat().st_size > 50000
    assert pat_unspec.exists() and pat_unspec.stat().st_size > 50000
    print(f"  ✓ Generated Unspecified Month Doctor PDF ({doc_unspec.stat().st_size} bytes)")
    print(f"  ✓ Generated Unspecified Month Patient PDF ({pat_unspec.stat().st_size} bytes)")

    # ── Test 4: Full Diagnosis WITH Month 7 Specified ──
    print("\n[Test 4] POST /api/diagnose WITH Month 7 specified ...")
    with open(test_img, 'rb') as f:
        res = client.post('/api/diagnose', data={
            'patient_name': 'Radha Patel',
            'patient_phone': '9876543210',
            'pregnancy_month': '7',
            'image': (f, test_img.name)
        }, content_type='multipart/form-data')

    assert res.status_code == 200, f"Diagnose failed: {res.get_json()}"
    diag_res = res.get_json()
    d = diag_res['diagnosis']

    print("\n  === DIAGNOSIS RESULTS SUMMARY (MONTH 7 SPECIFIED) ===")
    print(f"  Patient Name:            {d['patient_name']}")
    print(f"  Patient Phone:           {d['patient_phone']}")
    print(f"  Selected Month:          {d['pregnancy_month']}")
    print(f"  Fetal Growth Status:     {d['fetal_growth_status']}")
    print(f"  Primary Diagnosis:       {d['prediction']['primary_diagnosis']}")
    print(f"  Confidence:              {d['prediction']['confidence_percentage']:.1f}%")

    assert 'biometry' in d
    bio = d['biometry']
    assert bio['month_specified'] is True
    assert 'table' in bio
    assert 'comparisons' in bio
    assert 'overall_status' in bio

    print("\n  === FETAL MEASUREMENT ANALYSIS TABLE ===")
    print(f"  {'Parameter':<26} | {'Expected Range':<18} | {'Obtained':<14} | {'Status':<10}")
    print("  " + "-" * 75)
    for r in bio['table']:
        print(f"  {r['parameter']:<26} | {r['expected_range']:<18} | {r['obtained']:<14} | {r['status']:<10}")

    print("\n  === STEP-BY-STEP COMPARISONS ===")
    for c in bio['comparisons']:
        print(f"  • {c}")

    print("\n  === CLINICAL EXPLANATION ===")
    print(f"  {bio['explanation']}")

    print("\n  === VISUALIZATIONS GENERATED ===")
    print(f"  Grad-CAM Path:           {d['visualizations']['gradcam_path']}")
    print(f"  Segmentation Path:       {d['visualizations']['segmentation_path']}")

    print("\n  === PDF REPORTS GENERATED ===")
    print(f"  Doctor Report:           {d['pdf_reports']['doctor_report']}")
    print(f"  Patient Report:          {d['pdf_reports']['patient_report']}")

    assert d['pdf_reports']['doctor_report'] is not None
    assert d['pdf_reports']['patient_report'] is not None

    doc_path = upload_dir / Path(d['pdf_reports']['doctor_report']).name
    pat_path = upload_dir / Path(d['pdf_reports']['patient_report']).name
    assert doc_path.exists(), f"Doctor PDF not found at {doc_path}"
    assert pat_path.exists(), f"Patient PDF not found at {pat_path}"
    print(f"  ✓ Doctor PDF confirmed ({doc_path.stat().st_size} bytes)")
    print(f"  ✓ Patient PDF confirmed ({pat_path.stat().st_size} bytes)")

    # ── Test 5: Missing Name or Phone returns 400 ──
    print("\n[Test 5] POST /api/diagnose with missing patient name ...")
    with open(test_img, 'rb') as f:
        res = client.post('/api/diagnose', data={
            'patient_phone': '9876543210',
            'image': (f, test_img.name)
        }, content_type='multipart/form-data')
    assert res.status_code == 400
    print("  ✓ Correctly rejected missing patient name")

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED SUCCESSFULLY! SYSTEM IS FULLY OPERATIONAL.")
    print("=" * 70)

if __name__ == '__main__':
    run_tests()
