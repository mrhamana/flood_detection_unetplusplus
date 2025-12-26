# Makefile for compiling the Beamer presentation

# Main file name (without extension)
MAIN = presentation

# Compiler
LATEX = pdflatex

# Compiler flags
LATEXFLAGS = -interaction=nonstopmode -halt-on-error

# Default target
all: $(MAIN).pdf

# Compile the PDF
$(MAIN).pdf: $(MAIN).tex
	$(LATEX) $(LATEXFLAGS) $(MAIN).tex
	$(LATEX) $(LATEXFLAGS) $(MAIN).tex

# Clean auxiliary files
clean:
	rm -f *.aux *.log *.nav *.out *.snm *.toc *.vrb *.bbl *.blg

# Clean everything including PDF
cleanall: clean
	rm -f $(MAIN).pdf

# View the PDF
view: $(MAIN).pdf
	xdg-open $(MAIN).pdf 2>/dev/null || open $(MAIN).pdf 2>/dev/null || echo "Please open $(MAIN).pdf manually"

.PHONY: all clean cleanall view
