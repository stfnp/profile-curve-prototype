# Profile editor

A prototype for designing bow limb profiles as a chain of segments, constrained by user-defined dimensions.

## Usage

The editor consists of a detail panel on the left and a graphical editor on the right.
Most actions, such as creating and deleting segments or specifying their dimensions, can be done in either view.

### Creating and deleting segments

New segments can be added to the profile curve by clicking the green `+` button.
To insert a new segment in between, right-click on an existing segment and select *split segment here*.
This will split the selected segment without changing the shape of the curve.
A selected segment can be deleted either via the right-click menu or by pressing `Delete`.

![Screenshot](screenshots/create-insert-delete.gif)

### Adding and removing dimensions

New segments start as a `line`, the simplest type of segment.
A `line` is defined by a single dimension, which is its length by default.
By specifying additional dimensions on a segment, its type can be upgraded to `arc` (2 dimensions) or `spiral` (3 dimensions).
Conversely, deleting dimensions will downgrade the segment type again.
The type of a dimension (`length`, `radius`, `angle`, `x`, `y`) can be changed with the right-click menu.

![Screenshot](screenshots/add-remove-dimensions.gif)

### Changing a dimension's reference

Dimensions can be specified relative to any of the previous nodes in the curve.
Changing the reference node can be done by grabbing the start of the dimension graphic and dropping it onto a different node.
This works for dimensions of type `length`, `angle`, `x` and `y`.

![Screenshot](screenshots/change-reference-node.gif)

### Radius equality constraints

A radius dimension can be either specified as a number or by an equality constraint with respect to the previous segment.
By dragging a radius and dropping it onto the previous node, the radius is automatically set as equal to that of the previous segment.
This way, profiles with continuous curvature can be constructed more easily.

![Screenshot](screenshots/radius-equality-constraint.gif)

### Interactive editing

Segments and nodes can be dragged with the mouse to interactively change the shape of the curve.
This updates the dimensions of the selected segment automatically, but only when the change is compatible with the dimensions of the subsequent segments.
Two additional editing modes are available:

- Holding `Ctrl` while dragging ignores compatibility with subsequent segments
- Holding `Shift` while dragging keeps the length of the segment constant

![Screenshot](screenshots/interactive-editing.gif)

## Examples

### Reflex-deflex profile

Profile with a total length of 800mm, consisting of a deflexed and a reflexed segment.
The center node between the segments is given an angle of 0°, making it the point of maximum deflex, and a y-dimension that sets that deflex to 30mm.
Similarly, the end node is given an angle of 45° and a reflex of 70mm.

![Screenshot](screenshots/example1.png)

### Spline-like construction

Building a profile curve from a list of (x, y) points, similar to VirtualBow's current "Spline" segment, can be done by placing absolute x- and y-dimensions on each node.
Angles on the nodes are used to adjust the shape and curvature between them.

![Screenshot](screenshots/example2.png)

### The old way

The way the profile definition currently works in VirtualBow, by specifying each segment's length and radius of curvature, still works unchanged and produces the same curves.

![Screenshot](screenshots/example3.png)