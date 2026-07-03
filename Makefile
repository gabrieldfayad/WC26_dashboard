.PHONY: update update-retrain run install

# Refresh the live 2026 data from Wikipedia and re-run preprocessing.
update:
	python scripts/update_data.py

# Same, but also retrain the model on the refreshed data.
update-retrain:
	python scripts/update_data.py --retrain

# Launch the dashboard.
run:
	streamlit run app/main.py

# Install dependencies.
install:
	pip install -r requirements.txt
