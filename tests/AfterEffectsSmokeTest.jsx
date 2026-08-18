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
    var quarterImageFile = new File(
        outputFolder.fsName + "/better-ae-glass-smoke-quarter.png");
    var cpuImageFile = new File(
        outputFolder.fsName + "/better-ae-glass-smoke-cpu.png");
    var stressImageFile = new File(
        outputFolder.fsName + "/better-ae-glass-smoke-gpu-stress.png");
    var textBaselineImageFile = new File(
        outputFolder.fsName + "/better-ae-glass-text-baseline.png");
    var textGpuImageFile = new File(
        outputFolder.fsName + "/better-ae-glass-text-gpu.png");
    var textCpuImageFile = new File(
        outputFolder.fsName + "/better-ae-glass-text-cpu.png");

    function saveFrameAndWait(comp, image, label) {
        if (image.exists) {
            image.remove();
        }
        comp.saveFrameToPng(0, image);
        var frameDeadline = new Date().getTime() + 20000;
        while (!image.exists && new Date().getTime() < frameDeadline) {
            $.sleep(100);
        }
        if (!image.exists) {
            throw new Error(label + " saveFrameToPng did not create the expected frame.");
        }
    }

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
            "Better AE Glass Smoke Test", 1920, 1080, 1.0, 1.0, 30.0);

        var base = comp.layers.addSolid(
            [0.035, 0.055, 0.10], "Background", 1920, 1080, 1.0);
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
                2280,
                126,
                1.0);
            stripe.property("ADBE Transform Group")
                .property("ADBE Position")
                .setValue([960, 210 + index * 174]);
            stripe.property("ADBE Transform Group")
                .property("ADBE Rotate Z")
                .setValue(index % 2 === 0 ? -7 : 7);
        }

        var glass = comp.layers.addSolid(
            [1.0, 1.0, 1.0], "Glass", 1920, 1080, 1.0);
        glass.adjustmentLayer = true;

        var mask = glass.property("ADBE Mask Parade").addProperty("ADBE Mask Atom");
        var shape = new Shape();
        shape.closed = true;
        shape.vertices = [
            [570, 540],
            [960, 276],
            [1350, 540],
            [960, 804]
        ];
        shape.inTangents = [
            [0, 144],
            [-216, 0],
            [0, -144],
            [216, 0]
        ];
        shape.outTangents = [
            [0, -144],
            [216, 0],
            [0, 144],
            [-216, 0]
        ];
        mask.property("ADBE Mask Shape").setValue(shape);
        mask.maskMode = MaskMode.ADD;

        var effect = glass
            .property("ADBE Effect Parade")
            .addProperty("com.betterae.glass");
        if (!effect) {
            throw new Error("Effect match name com.betterae.glass was not registered.");
        }

        effect.property("Render Mode").setValue(2);
        effect.property("Refraction").setValue(78);
        effect.property("Depth").setValue(55);
        effect.property("Magnify").setValue(10);
        effect.property("Light Angle").setValue(-35);
        effect.property("Light Intensity").setValue(115);
        effect.property("Frost").setValue(12);
        effect.property("Dispersion").setValue(45);
        effect.property("Effect Scale").setValue(1.1);
        effect.property("Rim Scale").setValue(1.0);

        comp.time = 0;
        comp.resolutionFactor = [1, 1];
        saveFrameAndWait(comp, imageFile, "Full-resolution");
        comp.resolutionFactor = [4, 4];
        saveFrameAndWait(comp, quarterImageFile, "Quarter-resolution");
        effect.property("Render Mode").setValue(3);
        comp.resolutionFactor = [1, 1];
        saveFrameAndWait(comp, cpuImageFile, "CPU full-resolution");
        effect.property("Render Mode").setValue(2);
        effect.property("Frost").setValue(100);
        effect.property("Depth").setValue(100);
        effect.property("Dispersion").setValue(100);
        saveFrameAndWait(comp, stressImageFile, "GPU stress");

        // Reproduce AE's tightly cropped text result world. The adjustment
        // layer consumes the text through the layer-control matte while the
        // output remains the complete composition.
        var textComp = app.project.items.addComp(
            "Better AE Glass Cropped Text Test", 960, 540, 1.0, 1.0, 30.0);
        var textBase = textComp.layers.addSolid(
            [0.03, 0.05, 0.09], "Text Background", 960, 540, 1.0);
        textBase.moveToEnd();
        var textColors = [
            [0.08, 0.70, 0.95],
            [0.95, 0.25, 0.35],
            [0.95, 0.80, 0.15],
            [0.25, 0.90, 0.55]
        ];
        for (var textStripeIndex = 0;
             textStripeIndex < textColors.length;
             textStripeIndex++) {
            var textStripe = textComp.layers.addSolid(
                textColors[textStripeIndex],
                "Text Stripe " + textStripeIndex,
                180,
                700,
                1.0);
            textStripe.property("ADBE Transform Group")
                .property("ADBE Position")
                .setValue([150 + textStripeIndex * 230, 270]);
            textStripe.property("ADBE Transform Group")
                .property("ADBE Rotate Z")
                .setValue(textStripeIndex % 2 === 0 ? -8 : 8);
        }

        var textMatte = textComp.layers.addText("BetterAEGlass");
        var sourceText = textMatte.property("ADBE Text Properties")
            .property("ADBE Text Document");
        var textDocument = sourceText.value;
        textDocument.fontSize = 128;
        textDocument.applyFill = true;
        textDocument.fillColor = [0.92, 0.92, 0.92];
        textDocument.justification = ParagraphJustification.CENTER_JUSTIFY;
        sourceText.setValue(textDocument);
        textMatte.property("ADBE Transform Group")
            .property("ADBE Position")
            .setValue([480, 225]);

        var textGlass = textComp.layers.addSolid(
            [1.0, 1.0, 1.0], "Text Glass", 960, 540, 1.0);
        textGlass.adjustmentLayer = true;
        var textEffect = textGlass
            .property("ADBE Effect Parade")
            .addProperty("com.betterae.glass");
        textEffect.property("Glass Shape Layer").setValue(textMatte.index);
        textEffect.property("Enable Shape Layer").setValue(1);
        textEffect.property("Render Mode").setValue(2);
        textEffect.property("Refraction").setValue(78);
        textEffect.property("Depth").setValue(70);
        textEffect.property("Light Intensity").setValue(120);
        textEffect.property("Frost").setValue(8);
        textEffect.property("Dispersion").setValue(55);

        textComp.time = 0;
        textGlass.enabled = false;
        saveFrameAndWait(textComp, textBaselineImageFile, "Text baseline");
        textGlass.enabled = true;
        saveFrameAndWait(textComp, textGpuImageFile, "Cropped text GPU");
        textEffect.property("Render Mode").setValue(3);
        saveFrameAndWait(textComp, textCpuImageFile, "Cropped text CPU");
        app.endUndoGroup();
        writeResult(
            "PASS\n" +
            "effect=" + effect.name + "\n" +
            "matchName=" + effect.matchName + "\n" +
            "parameters=" + effect.numProperties + "\n" +
            "image=" + imageFile.fsName + "\n" +
            "quarterImage=" + quarterImageFile.fsName + "\n" +
            "cpuImage=" + cpuImageFile.fsName + "\n" +
            "stressImage=" + stressImageFile.fsName + "\n" +
            "textBaselineImage=" + textBaselineImageFile.fsName + "\n" +
            "textGpuImage=" + textGpuImageFile.fsName + "\n" +
            "textCpuImage=" + textCpuImageFile.fsName + "\n");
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
