# Flood Detection Pipeline Presentation

A professional Beamer presentation using the Metropolis theme that summarizes the flood detection project.

## Contents

- Project overview and objectives
- Dataset structure and format
- Complete pipeline architecture
- Data processing workflow
- Model architectures (YOLOv8 and UNet++)
- Implementation details
- Training and inference pipelines
- Results and comparison

## Requirements

### LaTeX Distribution

You need a LaTeX distribution installed on your system:

- **Linux:** TeX Live

  ```bash
  sudo apt-get install texlive-full
  # Or minimal installation:
  sudo apt-get install texlive-latex-base texlive-latex-extra texlive-fonts-recommended
  ```

- **macOS:** MacTeX

  ```bash
  brew install --cask mactex
  ```

- **Windows:** MiKTeX or TeX Live

### Metropolis Theme

The Metropolis theme should be included in most modern TeX distributions. If not:

```bash
# Install manually
tlmgr install beamertheme-metropolis
```

## Compilation

### Using Make

```bash
# Compile the presentation
make

# View the PDF
make view

# Clean auxiliary files
make clean

# Clean everything including PDF
make cleanall
```

### Using pdflatex directly

```bash
pdflatex presentation.tex
pdflatex presentation.tex  # Run twice for references
```

### Using latexmk (recommended)

```bash
latexmk -pdf presentation.tex
```

## Output

The compilation will generate `presentation.pdf` in the same directory.

## Customization

You can customize the presentation by editing `presentation.tex`:

- **Title/Author:** Lines 19-22
- **Colors:** Add after `\usetheme{metropolis}`
  ```latex
  \setbeamercolor{alerted text}{fg=blue}
  ```
- **Font:** Add after theme
  ```latex
  \usefonttheme{professionalfonts}
  ```

## Sections

1. **Introduction** - Overview and objectives
2. **Data Structure & Pipeline** - Data format and processing steps
3. **Model Architectures** - YOLOv8 and UNet++ details
4. **Implementation** - Training and inference details
5. **Results & Conclusion** - Model comparison and outcomes
6. **Appendix** - References and code structure

## Tips

- Use the Metropolis theme for clean, modern slides
- The presentation includes TikZ diagrams for visualizing architectures
- Code snippets are included with syntax highlighting
- Tables use booktabs for professional formatting

## Troubleshooting

### Missing packages

If you get missing package errors:

```bash
tlmgr install <package-name>
```

### Compilation errors

- Ensure you have all required LaTeX packages
- Run pdflatex twice to resolve references
- Check the .log file for detailed error messages

### Font issues

If you encounter font problems:

```bash
updmap-sys
```

## License

This presentation template is part of the Flood Detection project.
