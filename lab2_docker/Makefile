.PHONY: train evaluate build

build:
	docker build -t wine-ml-app .

train:
	docker run --rm -v $(PWD)/models:/app/models wine-ml-app python src/train.py

evaluate:
	docker run --rm -v $(PWD)/models:/app/models wine-ml-app python src/evaluate.py