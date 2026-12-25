Pyre in-app Help (mouse and keyboard)
=====================================

Online manual: https://connectomes.pitt.edu/how-to/correct-a-registration-in-pyre.html (Help → Online Manual)

The bindings below apply to the Source, Target, and Composite STOS windows.

Mouse Controls
--------------

Left button on a control point:
    * Click to select only that point
    * Shift+Click to add the point to, or remove it from, the selection
    * Drag to move the point
    * Shift+Drag to box-select, adding to or removing from the selection
    * Alt+Shift+Click to auto-align the point

Left button on empty space:
    * Click to clear the selection
    * Drag to box-select; Shift+Drag adds to or removes from the selection
    * Alt+Drag to lasso-select; Alt+Shift+Drag adds to or removes from the selection
    * Shift+Click to add a control point
    * Alt+Shift+Click to add a control point and auto-align it
    * Alt+Click to move the selected point to the cursor (exactly one point selected)
    * Ctrl+Drag to move all control points together, translating the mapped (source) image (one or no point selected)

Middle button:
    * Click to add a control point

Right button:
    * Drag to pan the view
    * Shift+Click on a control point to delete it

Scroll wheel:
    * Scroll to zoom about the cursor
    * Shift+Scroll to scale the transform about the cursor (only while no points are selected or queued for alignment)
    * Alt+Shift+Scroll for finer scale steps about the cursor
    * Ctrl+Scroll to rotate the mapped section about the cursor; Ctrl+Shift+Scroll rotates in finer steps

By transform type:
    * Mesh and RBF: every binding above. Deleting keeps at least three control points.
    * Grid: points can be moved but not added or deleted; adding or deleting offers to convert the transform to a mesh. Source points cannot be moved in the Source window; move them in the Target or Composite window.
    * Rigid: no control points. Drag moves the mapped image in the Source or Composite window, and Ctrl+Scroll rotates only in the Composite window. Adding a point offers to convert the transform to a mesh.

Keyboard Controls
-----------------

Navigation:
    * W, A, S, D: Pan the view
    * Page Up / Page Down: Zoom out / zoom in
    * M: Match the Source, Target, and Composite windows to this window's zoom, centered on the selected control point (when exactly one is selected) or on this window's view center

Display:
    * L: Show or hide transform mesh lines in this window
    * Click a mesh line (while mesh lines are shown): Highlight it, blue at one end and red at the other, in every window that shows mesh lines. Click away from the lines to clear it
    * T: Place a line over a tear or damaged area, in any window. Each click adds a vertex; click the last vertex again to finish, or click an existing tear line to join it and finish. Near an existing vertex the line snaps to it (a ring); elsewhere on a line a dot shows where a vertex will be added. To fork a tear, make the first click on it. The cursor is an orange crosshair while a line is being placed. Right-click erases the last vertex, and ends the command when none are left. Esc drops the unfinished line. Right-drag and the scroll wheel still move the view. Mesh triangles the lines cross are no longer drawn, so the image does not smear across the tear. Display only: the transform and the .stos do not change. The lines are saved at once in a file beside the .stos (<name>.stos.tears.json) and come back when you open it
    * Click a tear vertex (a ring marks the one under the cursor): Start placing a line from it, without pressing T
    * Shift+T: Remove the tear line under the cursor
    * F: Flip the source (mapped) image (also Transform → Flip Source Image)

Alignment:
    * Mesh / RBF: Space auto-aligns the selected points and the point under the cursor; Shift+Space auto-aligns every point. Holding Space aligns each point once: sweep the cursor over points to align them in turn, and release and press again to re-align one
    * Grid: Space auto-aligns like Mesh. Shift+Space runs one grid-refine pass (settings dialog, then a live preview). Registration → Refine w/ Grid runs the chosen number of passes as one job with a preview after each pass; several Shift+Space presses are not the same as that job.
    * Rigid: Space runs stos-brute on the whole section (downsampled to 1024 px) at the current angle, refining translation and scale; Shift+Space also searches the angle (+/-7.5 degrees in 1 degree steps). Both are also in the Registration menu
    * Esc (or Registration → Cancel Registration, or the status-bar Cancel): Cancel queued point alignments and any running refine/rotate job. Points already moved stay moved. While creating a point or dragging a selection box, Esc cancels that instead.

Editing:
    * Delete or Backspace: Delete the selected control points (Mesh and RBF)
    * Ctrl+Z: Undo a step
    * Ctrl+Y or Ctrl+X: Redo a step

Files and help:
    * Ctrl+O: Open a STOS file
    * Ctrl+S: Save the STOS file
    * F1: Show this help

Stos Directory window
---------------------

Stepping through the transform list (anywhere in Pyre, while the Stos Directory window has a folder loaded):
    * =: Load the previous transform (one row up)
    * Shift+= (the + key): Ten rows up
    * -: Load the next transform (one row down)
    * Shift+-: Ten rows down
    * Numeric keypad + / -: One row up / down (with Shift: ten rows)
    * Mouse back / forward buttons: Load the previous / next transform

While the Stos Directory window has focus:
    * Page Up / Page Down: Load the previous / next transform
    * Enter or double-click: Load the selected transform
    * Delete: Delete the selected row's automatic STOS file after confirmation (No is the default; the Manual override is never deleted)
    * F5: Re-scan the folder (Refresh)
