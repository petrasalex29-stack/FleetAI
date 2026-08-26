# FleetAI — Python Final

Versiunea finală Python/Streamlit a prototipului FleetAI.

## Ce este diferit față de versiunea HTML
- folosește direct modelele sklearn `.joblib` antrenate offline;
- Random Forest din aplicație este modelul real antrenat;
- Isolation Forest din aplicație este modelul real antrenat;
- Resetarea este realizată direct asupra stării simulatorului Python;
- Injectarea anomaliei produce o evoluție graduală pe 10 cicluri;
- aplicația are 20 de vehicule active simultan;
- graficul, FRS, alertele și probabilitățile se actualizează automat.

## Testare
Rulează:
`python test_engine.py`

Rezultatul trebuie să fie:
`TOATE TESTELE AU TRECUT`

## Rulare locală
`streamlit run app.py`

## Publicare
Pentru un URL public + QR, această versiune este potrivită pentru Streamlit Community Cloud.
După publicare, QR-ul poate indica direct către URL-ul aplicației.

## Notă academică
Datele live sunt sintetice. Modelele Machine Learning sunt însă modelele sklearn
antrenate offline pe datasetul sintetic de 1.800 deplasări.
