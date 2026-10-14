# SAM 3 Roto importer for Silhouette

Adds **Actions > SAM 3 Roto > Import .rbj...** to Silhouette 2025 or later. It reads the `.rbj` spline file that SAM 3 Roto exports and creates one Roto node in the active session: a layer per object (front object at the top, in the object's colour) and a Bezier shape per spline, keyed on the exported keys. Holes are Subtract shapes. A shape that starts or ends partway through the shot is hidden outside its frames with opacity keys. The whole import is one undo step.

## Install

The SAM 3 Roto installer copies this folder for you (optional task). By hand:

1. Copy the `sam3roto_sfx` folder somewhere Silhouette can read, for example a studio scripts share.
2. Point `SFX_SCRIPT_IMPORTS` at that folder (several folders are separated by `;`), or add the folder on Silhouette's Scripting preferences page.
3. Restart Silhouette.

The folder needs nothing outside Silhouette: Python standard library and Silhouette's own `fx` module only.

## Use

1. Make a session from the plate the shapes were exported from, with the same size, pixel aspect and start frame (a proxy-size session with the same aspect also works).
2. Run **Actions > SAM 3 Roto > Import .rbj...** and pick the file.

If the session does not match the plate, nothing is created and a message says what differs.

## Not yet checked in Silhouette

This importer has not been run in Silhouette yet; the host round trip (build plan step B6) checks it. Until then these points are assumptions: Bezier handles are absolute positions, shapes interpolate linearly between keys, a new object lands at the top of its layer, and a Subtract hole cuts only its own layer.
