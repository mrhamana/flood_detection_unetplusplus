#!/bin/bash
# Simple compilation script for the presentation

echo "Compiling presentation.tex..."

# Compile twice for references
pdflatex -interaction=nonstopmode presentation.tex
pdflatex -interaction=nonstopmode presentation.tex

# Check if PDF was generated
if [ -f "presentation.pdf" ]; then
    echo "✓ Compilation successful!"
    echo "  Output: presentation.pdf"
    
    # Clean up auxiliary files
    rm -f *.aux *.log *.nav *.out *.snm *.toc *.vrb
    echo "✓ Cleaned auxiliary files"
    
    # Ask if user wants to open the PDF
    read -p "Open PDF? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        xdg-open presentation.pdf 2>/dev/null || open presentation.pdf 2>/dev/null || echo "Please open presentation.pdf manually"
    fi
else
    echo "✗ Compilation failed!"
    echo "  Check the log file for errors"
    exit 1
fi
