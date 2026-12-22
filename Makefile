# make help lists the targets.
PYTHON ?= python3
CC ?= cc
STRICT = -std=c99 -Wall -Wextra -Werror -pedantic -O2
RUNTIME_C = $(wildcard runtime/*.c)
# $(CC), and gcc too if there is one
COMPILERS = $(sort $(CC) $(if $(shell command -v gcc),gcc))
EXAMPLES = $(sort $(wildcard examples/[0-9]*.py))

.PHONY: help test c examples

help:
	@echo 'make test      run all tests'
	@echo 'make c         compile the C runtime with the strict flags ($(COMPILERS))'
	@echo 'make examples  run every example'

test:
	$(PYTHON) -m unittest discover -s tests

c:
	@set -e; for cc in $(COMPILERS); do \
		mkdir -p build/c/$$cc; \
		for source in $(RUNTIME_C); do \
			object=build/c/$$cc/$$(basename $$source .c).o; \
			$$cc $(STRICT) -Iruntime -c $$source -o $$object; \
		done; \
		echo "$$cc: the runtime compiles with $(STRICT)"; \
	done

examples:
	@set -e; for example in $(EXAMPLES); do \
		echo "== $$example"; \
		PYTHONPATH=. $(PYTHON) $$example --out build/examples; \
	done
