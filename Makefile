.PHONY: test smoke
test:
	pytest -q

smoke:
	python scripts/collect_corpus.py --config configs/tiny.yaml --n 600
	python scripts/train_stage1.py --config configs/tiny.yaml
	python scripts/train_stage2.py --config configs/tiny.yaml
