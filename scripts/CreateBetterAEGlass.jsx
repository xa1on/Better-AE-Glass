(function createBetterAEGlass() {
    var MATCH_NAME = "com.betterae.glass";
    var comp = app.project.activeItem;

    if (!(comp instanceof CompItem) || comp.selectedLayers.length !== 1) {
        alert(
            "Better AE Glass\n\n" +
            "Open a composition and select exactly one untransformed, composition-size solid with masks.");
        return;
    }

    app.beginUndoGroup("Create Better AE Glass");
    try {
        var layer = comp.selectedLayers[0];
        var effects = layer.property("ADBE Effect Parade");
        var glassEffect = null;
        for (var index = 1; index <= effects.numProperties; index++) {
            if (effects.property(index).matchName === MATCH_NAME) {
                glassEffect = effects.property(index);
                break;
            }
        }
        if (!glassEffect) {
            glassEffect = effects.addProperty(MATCH_NAME);
        }
        if (!glassEffect) {
            throw new Error("The Better AE Glass effect is not installed.");
        }
        var masks = layer.property("ADBE Mask Parade");
        if (masks && masks.numProperties > 0) {
            for (var maskIndex = 1;
                 maskIndex <= masks.numProperties;
                 maskIndex++) {
                masks.property(maskIndex).maskMode = MaskMode.NONE;
            }
        }
    } catch (error) {
        alert("Better AE Glass\n\n" + error.toString());
    }
    app.endUndoGroup();
}());
