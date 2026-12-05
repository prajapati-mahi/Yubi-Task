IMAGE_NAME := yubi-bond-engine:latest

.PHONY: run build test sample bench local-run clean

run: build
	docker run --rm $(IMAGE_NAME)

build:
	docker build -t $(IMAGE_NAME) .

test: build
	docker run --rm $(IMAGE_NAME) python -m pytest tests -v

sample: build
	docker run --rm $(IMAGE_NAME) python -m bond_engine price \
		--input data/sample_portfolio.json \
		--curve data/sample_zero_curve.json \
		--demand data/sample_demand.csv \
		--output output/sample_results.json

bench: build
	docker run --rm $(IMAGE_NAME) python -m bond_engine benchmark --n-bonds 10000 --seed 42

local-run:
	PYTHONPATH=src python -m pytest tests -v
	PYTHONPATH=src python -m bond_engine price \
		--input data/sample_portfolio.json \
		--curve data/sample_zero_curve.json \
		--demand data/sample_demand.csv \
		--output output/sample_results.json
	PYTHONPATH=src python -m bond_engine benchmark --n-bonds 10000 --seed 42 --output output/benchmark.json

clean:
	rm -rf output .pytest_cache src/bond_engine/__pycache__ tests/__pycache__
