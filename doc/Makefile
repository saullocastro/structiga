# Documentation: "make html" builds it in build/html, "make check" checks the docstrings. Warnings are errors with SPHINXOPTS=-W.
SPHINXOPTS    =
SPHINXBUILD   = sphinx-build
BUILDDIR      = build

.PHONY: clean html linkcheck check

clean:
	rm -rf $(BUILDDIR)/*

html linkcheck:
	$(SPHINXBUILD) -b $@ -d $(BUILDDIR)/doctrees $(SPHINXOPTS) source $(BUILDDIR)/$@

check:
	python check_docs.py
