# Profile editor

A prototype for designing bow limb profiles as a chain of segments, constrained by user-defined dimensions.

![Screenshot](screenshot1.png)

## Usage

### Segments

- New segments can be added to the profile curve by clicking the green `+` button

- New segments start as a `line`, the most simple type of segment. A `line` is defined by a single dimension, which is its length by default.

- By specifying additional dimensions on a segment, its type can be upgraded to `arc` (2 dimensions) and `spiral` (3 dimensions). Conversely, deleting dimensions will downgrade the segment type again.

- Segments can be deleted by using the right-click menu or by selecting them and pressing `delete`

- Segments can be inserted inbetween by right clicking a point and selecting *split segment here*

### Dimensions

- The type of a dimension (`length`, `radius`, `angle`, `x`, `y`) can be changed either by right-clicking the dimension in the plot or via the dropdowns on the bottom left
 
- Dimensions can be given a value by either double-clicking their number label in the plot or via the textfield on the bottom left

- Dimensions can be assigned a different node as their point of reference either by dragging the left of the dimension graphic onto a different node or via the dropdowns on the bottom left. A segment's dimensions can only refer to nodes that come before it, never after.

- Segments and nodes can be dragged with the mouse to interactively change the shape of the curve. This updates the dimensions of the selected segment automatically, but only if the desired change is compatible with the dimensions of the subsequent segments.
  - Holding `Ctrl` while dragging ignores compatibility with subsequent segments
  - Holding `Shift` while dragging keeps the length of the segment constant

## Examples

### Reflex-deflex profile, with specified maximum reflex and deflex

![Screenshot](screenshot2.png)

### Spline-like construction with specified points and angles

![Screenshot](screenshot3.png)

### The old way, specifying segments by length and radius, is still possible

![Screenshot](screenshot4.png)