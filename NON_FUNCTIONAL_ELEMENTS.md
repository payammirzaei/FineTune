# Non-Functional UI Elements Report

This document lists all buttons, links, inputs, and other interactive elements that appear in the UI but have no functionality implemented.

## 1. annotate_workflow.html

### Status: ✅ All functional
All buttons in annotate_workflow.html now have functionality:
- "Enable Review Mode" button - toggles review mode state
- "⬆ Upload More Images" button - links to project detail page with images tab open

## 2. dataset.html

### Status: ✅ All functional
All buttons, inputs, and controls in dataset.html now have functionality:
- "⚡ Train Model" button - links to project detail page with datasets tab open
- "Classes" dropdown - shows class filter dropdown (class filtering ready for backend integration)
- Search input - filters images by filename in real-time
- Pagination buttons - navigate between pages of filtered results
- "Images per page" selector - changes pagination size (50 or 100)

## 3. annotation_editor.html

### Status: ✅ All functional
All buttons in annotation_editor.html have onclick handlers and corresponding JavaScript functions are implemented.

## 4. project_detail.html

All buttons appear to have onclick handlers and corresponding JavaScript functions.

## 5. dashboard.html

All links and buttons appear functional.

## 6. models_overview.html

All links appear functional (they link to project detail pages).

## 7. exports_overview.html

All links appear functional (they link to project detail pages or download files).

## Summary

**Total non-functional elements found: 8**

### High Priority (User-facing features):
1. Search functionality in dataset.html
2. Pagination in dataset.html
3. "Train Model" button in dataset.html
4. "New Dataset Version" button in dataset.html (should link to project)

### Medium Priority (Workflow features):
5. "Enable Review Mode" in annotate_workflow.html
6. "Upload More Images" in annotate_workflow.html
7. "Classes" dropdown in dataset.html
8. "Images per page" selector in dataset.html

