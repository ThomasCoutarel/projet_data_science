#!/usr/bin/env python3
"""
=============================================================================
 TEST DE L'API — Marketing ROI Prediction
 
 USAGE :
   1. Terminal 1 → Lancer l'API :
        cd marketing_roi_project
        uvicorn api.main:app --reload --port 8000
   
   2. Terminal 2 → Lancer ce script :
        python api/test_api.py
   
   OU tester manuellement avec curl (voir en bas du fichier)
=============================================================================
"""

import requests
import json
import sys

BASE_URL = "http://localhost:8000"


def test_health():
    """Test GET /health"""
    print("=" * 60)
    print(" TEST 1 : GET /health")
    print("=" * 60)
    
    resp = requests.get(f"{BASE_URL}/health")
    print(f"   Status Code : {resp.status_code}")
    print(f"   Réponse     : {json.dumps(resp.json(), indent=2)}")
    
    assert resp.status_code == 200, "❌ /health devrait retourner 200"
    assert resp.json()["status"] == "healthy", "❌ status devrait être 'healthy'"
    assert resp.json()["model_loaded"] == True, "❌ model_loaded devrait être True"
    print("    PASS\n")


def test_model_info():
    """Test GET /model-info"""
    print("=" * 60)
    print(" TEST 2 : GET /model-info")
    print("=" * 60)
    
    resp = requests.get(f"{BASE_URL}/model-info")
    print(f"   Status Code : {resp.status_code}")
    print(f"   Réponse     : {json.dumps(resp.json(), indent=2)}")
    
    assert resp.status_code == 200, "❌ /model-info devrait retourner 200"
    assert "features" in resp.json(), "❌ devrait contenir 'features'"
    assert resp.json()["target"] == "Sales", "❌ target devrait être 'Sales'"
    print("    PASS\n")


def test_predict_valid():
    """Test POST /predict avec données valides"""
    print("=" * 60)
    print("📌 TEST 3 : POST /predict (données valides)")
    print("=" * 60)
    
    payload = {
        "TV": 50,
        "Radio": 20,
        "Social_Media": 5,
        "Influencer": "Macro"
    }
    print(f"   Requête : {json.dumps(payload)}")
    
    resp = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"   Status Code : {resp.status_code}")
    print(f"   Réponse     : {json.dumps(resp.json(), indent=2)}")
    
    data = resp.json()
    assert resp.status_code == 200, "❌ devrait retourner 200"
    assert "predicted_sales" in data, "❌ devrait contenir 'predicted_sales'"
    assert data["predicted_sales"] > 0, "❌ les ventes prédites doivent être > 0"
    assert data["total_budget"] == 75.0, "❌ budget total devrait être 75.0"
    assert data["estimated_roi"] > 0, "❌ le ROI devrait être > 0"
    print("    PASS\n")


def test_predict_all_influencers():
    """Test POST /predict avec chaque type d'influenceur"""
    print("=" * 60)
    print(" TEST 4 : POST /predict (4 types d'influenceurs)")
    print("=" * 60)
    
    for inf in ["Mega", "Macro", "Micro", "Nano"]:
        payload = {"TV": 60, "Radio": 15, "Social_Media": 3, "Influencer": inf}
        resp = requests.post(f"{BASE_URL}/predict", json=payload)
        data = resp.json()
        print(f"   {inf:5s} → Ventes = {data['predicted_sales']:.2f} M€, ROI = {data['estimated_roi']:.2f}x")
        assert resp.status_code == 200
    
    print("    PASS\n")


def test_predict_edge_cases():
    """Test POST /predict avec des cas limites"""
    print("=" * 60)
    print(" TEST 5 : POST /predict (cas limites)")
    print("=" * 60)
    
    # Budget minimal
    payload = {"TV": 0, "Radio": 0, "Social_Media": 0, "Influencer": "Nano"}
    resp = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"   Budget 0    → Status {resp.status_code}, Ventes = {resp.json()['predicted_sales']:.2f} M€")
    
    # Budget maximal
    payload = {"TV": 100, "Radio": 50, "Social_Media": 15, "Influencer": "Mega"}
    resp = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"   Budget max  → Status {resp.status_code}, Ventes = {resp.json()['predicted_sales']:.2f} M€")
    
    print("    PASS\n")


def test_predict_invalid_influencer():
    """Test POST /predict avec un influenceur invalide"""
    print("=" * 60)
    print(" TEST 6 : POST /predict (influenceur invalide → erreur 400)")
    print("=" * 60)
    
    payload = {"TV": 50, "Radio": 20, "Social_Media": 5, "Influencer": "Invalid"}
    resp = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"   Status Code : {resp.status_code}")
    print(f"   Réponse     : {resp.json()}")
    
    assert resp.status_code == 400, "❌ devrait retourner 400 pour un influenceur invalide"
    print("    PASS\n")


def test_predict_missing_field():
    """Test POST /predict avec un champ manquant"""
    print("=" * 60)
    print(" TEST 7 : POST /predict (champ manquant → erreur 422)")
    print("=" * 60)
    
    payload = {"TV": 50, "Radio": 20}  # Social_Media et Influencer manquants
    resp = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"   Status Code : {resp.status_code}")
    print(f"   Réponse     : {resp.json()['detail'][0]['msg'] if resp.status_code == 422 else resp.json()}")
    
    assert resp.status_code == 422, "❌ devrait retourner 422 pour champs manquants"
    print("    PASS\n")


def test_predict_negative_budget():
    """Test POST /predict avec budget négatif"""
    print("=" * 60)
    print(" TEST 8 : POST /predict (budget négatif → erreur 422)")
    print("=" * 60)
    
    payload = {"TV": -10, "Radio": 20, "Social_Media": 5, "Influencer": "Mega"}
    resp = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"   Status Code : {resp.status_code}")
    
    assert resp.status_code == 422, "❌ devrait retourner 422 pour budget négatif"
    print("    PASS\n")


if __name__ == "__main__":
    print("\n" + "" * 30)
    print("  TESTS DE L'API — Marketing ROI Prediction")
    print("" * 30 + "\n")
    
    try:
        requests.get(f"{BASE_URL}/health", timeout=2)
    except requests.ConnectionError:
        print("❌ L'API n'est pas démarrée !")
        print("   Lance d'abord dans un autre terminal :")
        print("   cd marketing_roi_project")
        print("   uvicorn api.main:app --reload --port 8000")
        sys.exit(1)
    
    tests = [
        test_health,
        test_model_info,
        test_predict_valid,
        test_predict_all_influencers,
        test_predict_edge_cases,
        test_predict_invalid_influencer,
        test_predict_missing_field,
        test_predict_negative_budget,
    ]
    
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"    FAIL : {e}")
            failed += 1
        except Exception as e:
            print(f"    ERROR : {e}")
            failed += 1
    
    print("=" * 60)
    print(f"  RÉSULTAT : {passed}/{passed + failed} tests passés")
    if failed == 0:
        print("   TOUS LES TESTS PASSENT")
    else:
        print(f"  ❌ {failed} test(s) échoué(s)")
    print("=" * 60)


# =====================================================================
# TESTS MANUELS AVEC CURL (copier-coller dans le terminal)
# =====================================================================
#
# 1. Health check :
#    curl http://localhost:8000/health
#
# 2. Model info :
#    curl http://localhost:8000/model-info
#
# 3. Prédiction :
#    curl -X POST http://localhost:8000/predict \
#      -H "Content-Type: application/json" \
#      -d '{"TV": 50, "Radio": 20, "Social_Media": 5, "Influencer": "Macro"}'
#
# 4. Erreur (influenceur invalide) :
#    curl -X POST http://localhost:8000/predict \
#      -H "Content-Type: application/json" \
#      -d '{"TV": 50, "Radio": 20, "Social_Media": 5, "Influencer": "Invalid"}'
#
# 5. Documentation Swagger (dans le navigateur) :
#    http://localhost:8000/docs
#
