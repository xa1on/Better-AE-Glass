(function () {
    var scriptFile = new File($.fileName);
    var projectRoot = scriptFile.parent.parent;
    var outputFolder = new Folder(projectRoot.fsName + "/test-output");
    if (!outputFolder.exists) {
        outputFolder.create();
    }
    var resultFile = new File(outputFolder.fsName + "/smoke-result.txt");
    var pendingResultFile = new File(outputFolder.fsName + "/smoke-result.pending");
    var imageFile = new File(outputFolder.fsName + "/better-ae-glass-smoke.png");

    function writeResult(text) {
        pendingResultFile.encoding = "UTF-8";
        if (!pendingResultFile.open("w")) {
            return;
        }
        pendingResultFile.write(text);
        pendingResultFile.close();
        if (resultFile.exists) {
            resultFile.remove();
        }
        pendingResultFile.rename(resultFile.name);
    }

    try {
        if (app.project) {
            app.project.close(CloseOptions.DO_NOT_SAVE_CHANGES);
        }
        app.newProject();
        app.beginUndoGroup("Better AE Glass smoke test");

        var comp = app.project.items.addComp(
            "Better AE Glass Smoke Test", 640, 360, 1.0, 1.0, 30.0);

        var base = comp.layers.addSolid(
            [0.035, 0.055, 0.10], "Background", 640, 360, 1.0);
        base.moveToEnd();

        var colors = [
            [0.10, 0.60, 1.00],
            [0.95, 0.22, 0.42],
            [0.95, 0.78, 0.18],
            [0.35, 0.90, 0.70],
            [0.58, 0.28, 1.00]
        ];
        for (var index = 0; index < colors.length; index++) {
            var stripe = comp.layers.addSolid(
                colors[index],
                "Stripe " + (index + 1),
                760,
                42,
                1.0);
            stripe.property("ADBE Transform Group")
                .property("ADBE Position")
                .setValue([320, 70 + index * 58]);
            stripe.property("ADBE Transform Group")
                .property("ADBE Rotate Z")
                .setValue(index % 2 === 0 ? -7 : 7);
        }

        var glass = comp.layers.addSolid(
            [1.0, 1.0, 1.0], "Glass", 640, 360, 1.0);
        glass.adjustmentLayer = true;

        var mask = glass.property("ADBE Mask Parade").addProperty("ADBE Mask Atom");
        var shape = new Shape();
        shape.closed = true;
        shape.vertices = [
            [190, 180],
            [320, 92],
            [450, 180],
            [320, 268]
        ];
        shape.inTangents = [
            [0, 48],
            [-72, 0],
            [0, -48],
            [72, 0]
        ];
        shape.outTangents = [
            [0, -48],
            [72, 0],
            [0, 48],
            [-72, 0]
        ];
        mask.property("ADBE Mask Shape").setValue(shape);
        mask.maskMode = MaskMode.NONE;

        var effect = glass
            .property("ADBE Effect Parade")
            .addProperty("com.betterae.glass");
        if (!effect) {
            throw new Error("Effect match name com.betterae.glass was not registered.");
        }

        effect.property("Refraction").setValue(78);
        effect.property("Depth").setValue(55);
        effect.property("Magnify").setValue(10);
        effect.property("Light Angle").setValue(-35);
        effect.property("Light Intensity").setValue(115);
        effect.property("Frost").setValue(12);
        effect.property("Dispersion").setValue(45);
        effect.property("Splay").setValue(10);
        effect.property("Effect Scale").setValue(1.1);
        effect.property("Rim Scale").setValue(1.0);

        comp.time = 0;
        comp.saveFrameToPng(0, imageFile);
        var frameDeadline = new Date().getTime() + 20000;
        while (!imageFile.exists && new Date().getTime() < frameDeadline) {
            $.sleep(100);
        }
        if (!imageFile.exists) {
            throw new Error("saveFrameToPng did not create the expected frame.");
        }
        app.endUndoGroup();
        writeResult(
            "PASS\n" +
            "effect=" + effect.name + "\n" +
            "matchName=" + effect.matchName + "\n" +
            "parameters=" + effect.numProperties + "\n" +
            "image=" + imageFile.fsName + "\n");
        app.project.close(CloseOptions.DO_NOT_SAVE_CHANGES);
        app.quit();
    } catch (error) {
        try {
            app.endUndoGroup();
        } catch (ignored) {
        }
        writeResult(
            "FAIL\n" +
            "message=" + error.toString() + "\n" +
            "line=" + error.line + "\n");
        try {
            app.project.close(CloseOptions.DO_NOT_SAVE_CHANGES);
        } catch (ignoredClose) {
        }
        app.quit();
    }
}());
