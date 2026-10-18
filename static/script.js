"use strict";


/* =====================================================
   GLOBAL STATE
===================================================== */

const state = {

    hideFile: null,

    extractFile: null,

    detectFile: null,

    hideCapacity: 0

};


/* =====================================================
   DOM READY
===================================================== */

document.addEventListener(
    "DOMContentLoaded",
    () => {

        initializeTabs();

        initializeTheme();

        initializeFilePicker(
            "hideAudio",
            "hideDropzone",
            "hideFileName",
            (file) => {

                state.hideFile = file;

                checkAudioCapacity(file);

            }
        );


        initializeFilePicker(
            "extractAudio",
            "extractDropzone",
            "extractFileName",
            (file) => {

                state.extractFile = file;

            }
        );


        initializeFilePicker(
            "detectAudio",
            "detectDropzone",
            "detectFileName",
            (file) => {

                state.detectFile = file;

            }
        );


        initializePasswordButtons();

        initializeHideForm();

        initializeExtractForm();

        initializeDetectForm();

        initializeCopyButton();

        initializeMessageCounter();

        console.log(
            "Secure Audio Communication loaded successfully."
        );

    }
);


/* =====================================================
   TABS
===================================================== */

function initializeTabs() {

    const tabButtons =
        document.querySelectorAll(
            "[data-tab]"
        );

    const panels =
        document.querySelectorAll(
            "[data-panel]"
        );


    tabButtons.forEach(
        (button) => {

            button.addEventListener(
                "click",
                () => {

                    const target =
                        button.dataset.tab;


                    tabButtons.forEach(
                        (item) => {

                            item.classList.remove(
                                "active"
                            );

                        }
                    );


                    panels.forEach(
                        (panel) => {

                            panel.classList.remove(
                                "active"
                            );

                        }
                    );


                    button.classList.add(
                        "active"
                    );


                    const panel =
                        document.querySelector(
                            `[data-panel="${target}"]`
                        );


                    if (panel) {

                        panel.classList.add(
                            "active"
                        );

                    }

                }
            );

        }
    );

}


/* =====================================================
   THEME
===================================================== */

function initializeTheme() {

    const button =
        document.getElementById(
            "themeToggle"
        );


    if (!button) {
        return;
    }


    const savedTheme =
        localStorage.getItem(
            "sac-theme"
        );


    if (savedTheme === "light") {

        document.documentElement.dataset.theme =
            "light";

        button.textContent = "☀️";

    } else {

        document.documentElement.dataset.theme =
            "dark";

        button.textContent = "🌙";

    }


    button.addEventListener(
        "click",
        () => {

            const current =
                document.documentElement.dataset.theme;


            if (current === "light") {

                document.documentElement.dataset.theme =
                    "dark";

                localStorage.setItem(
                    "sac-theme",
                    "dark"
                );

                button.textContent = "🌙";

            } else {

                document.documentElement.dataset.theme =
                    "light";

                localStorage.setItem(
                    "sac-theme",
                    "light"
                );

                button.textContent = "☀️";

            }

        }
    );

}


/* =====================================================
   FILE PICKER
===================================================== */

function initializeFilePicker(
    inputId,
    dropzoneId,
    fileNameId,
    callback
) {

    const input =
        document.getElementById(
            inputId
        );

    const dropzone =
        document.getElementById(
            dropzoneId
        );

    const fileName =
        document.getElementById(
            fileNameId
        );


    if (
        !input ||
        !dropzone ||
        !fileName
    ) {

        console.error(
            "File picker elements missing:",
            inputId
        );

        return;

    }


    /* ---------------------------------------------
       CLICK
    --------------------------------------------- */

    dropzone.addEventListener(
        "click",
        () => {

            input.click();

        }
    );


    /* ---------------------------------------------
       KEYBOARD
    --------------------------------------------- */

    dropzone.addEventListener(
        "keydown",
        (event) => {

            if (
                event.key === "Enter" ||
                event.key === " "
            ) {

                event.preventDefault();

                input.click();

            }

        }
    );


    /* ---------------------------------------------
       INPUT CHANGE
    --------------------------------------------- */

    input.addEventListener(
        "change",
        () => {

            if (
                input.files &&
                input.files.length > 0
            ) {

                handleSelectedFile(
                    input.files[0],
                    fileName,
                    callback
                );

            }

        }
    );


    /* ---------------------------------------------
       DRAG OVER
    --------------------------------------------- */

    [
        "dragenter",
        "dragover"
    ].forEach(
        (eventName) => {

            dropzone.addEventListener(
                eventName,
                (event) => {

                    event.preventDefault();

                    event.stopPropagation();

                    dropzone.classList.add(
                        "dragover"
                    );

                }
            );

        }
    );


    /* ---------------------------------------------
       DRAG LEAVE
    --------------------------------------------- */

    [
        "dragleave",
        "dragend"
    ].forEach(
        (eventName) => {

            dropzone.addEventListener(
                eventName,
                (event) => {

                    event.preventDefault();

                    dropzone.classList.remove(
                        "dragover"
                    );

                }
            );

        }
    );


    /* ---------------------------------------------
       DROP
    --------------------------------------------- */

    dropzone.addEventListener(
        "drop",
        (event) => {

            event.preventDefault();

            event.stopPropagation();

            dropzone.classList.remove(
                "dragover"
            );


            const files =
                event.dataTransfer.files;


            if (
                files &&
                files.length > 0
            ) {

                handleSelectedFile(
                    files[0],
                    fileName,
                    callback
                );

            }

        }
    );

}


/* =====================================================
   HANDLE SELECTED FILE
===================================================== */

function handleSelectedFile(
    file,
    fileNameElement,
    callback
) {

    if (!file) {
        return;
    }


    const lowerName =
        file.name.toLowerCase();


    if (
        !lowerName.endsWith(".wav")
    ) {

        showToast(
            "Please select a WAV audio file.",
            "error"
        );

        return;

    }


    const maxSize =
        20 * 1024 * 1024;


    if (file.size > maxSize) {

        showToast(
            "File must be smaller than 20 MB.",
            "error"
        );

        return;

    }


    fileNameElement.textContent =
        `${file.name} (${formatBytes(file.size)})`;


    callback(file);


    showToast(
        "WAV file selected.",
        "success"
    );

}


/* =====================================================
   AUDIO CAPACITY
===================================================== */

async function checkAudioCapacity(file) {

    const capacityElement =
        document.getElementById(
            "hideCapacity"
        );


    if (!capacityElement) {
        return;
    }


    capacityElement.textContent =
        "Checking audio capacity...";


    try {

        const arrayBuffer =
            await file.arrayBuffer();


        const info =
            parseWavInfo(arrayBuffer);


        if (!info.valid) {

            throw new Error(
                info.error ||
                "Invalid WAV file."
            );

        }


        const method =
            document.getElementById(
                "hideMethod"
            ).value;


        const maxBytes =
            calculateCapacity(
                info,
                method
            );


        state.hideCapacity =
            maxBytes;


        capacityElement.textContent =
            `Maximum message size: ${formatBytes(maxBytes)} (${maxBytes} bytes)`;

        updateMessageCounter();


    } catch (error) {

        state.hideCapacity = 0;

        capacityElement.textContent =
            error.message;

        showToast(
            error.message,
            "error"
        );

    }

}


/* =====================================================
   PARSE WAV
===================================================== */

function parseWavInfo(buffer) {

    const view =
        new DataView(buffer);


    if (buffer.byteLength < 44) {

        return {
            valid: false,
            error: "WAV file is too small."
        };

    }


    const riff =
        readAscii(
            view,
            0,
            4
        );


    const wave =
        readAscii(
            view,
            8,
            4
        );


    if (
        riff !== "RIFF" ||
        wave !== "WAVE"
    ) {

        return {
            valid: false,
            error: "This is not a valid RIFF/WAVE file."
        };

    }


    let offset = 12;

    let channels = null;

    let bitsPerSample = null;

    let audioFormat = null;

    let dataBytes = 0;


    while (
        offset + 8 <= buffer.byteLength
    ) {

        const chunkId =
            readAscii(
                view,
                offset,
                4
            );


        const chunkSize =
            view.getUint32(
                offset + 4,
                true
            );


        const chunkData =
            offset + 8;


        if (
            chunkId === "fmt " &&
            chunkSize >= 16 &&
            chunkData + 16 <= buffer.byteLength
        ) {

            audioFormat =
                view.getUint16(
                    chunkData,
                    true
                );


            channels =
                view.getUint16(
                    chunkData + 2,
                    true
                );


            bitsPerSample =
                view.getUint16(
                    chunkData + 14,
                    true
                );

        }


        if (
            chunkId === "data"
        ) {

            dataBytes =
                Math.min(
                    chunkSize,
                    buffer.byteLength - chunkData
                );

            break;

        }


        offset =
            chunkData +
            chunkSize +
            (chunkSize % 2);

    }


    if (
        audioFormat !== 1
    ) {

        return {
            valid: false,
            error: "Only PCM WAV files are supported."
        };

    }


    if (
        bitsPerSample !== 16
    ) {

        return {
            valid: false,
            error: "Only 16-bit PCM WAV files are supported."
        };

    }


    if (
        !channels ||
        !dataBytes
    ) {

        return {
            valid: false,
            error: "Could not find valid WAV audio data."
        };

    }


    const samples =
        Math.floor(
            dataBytes / 2
        );


    return {

        valid: true,

        channels,

        bitsPerSample,

        audioFormat,

        dataBytes,

        samples

    };

}


/* =====================================================
   CALCULATE CAPACITY
===================================================== */

function calculateCapacity(
    info,
    method
) {

    if (method === "lsb") {

        const payloadBytes =
            Math.floor(
                Math.max(
                    0,
                    info.samples - 32
                ) / 8
            );


        // 4 MAGIC
        // 16 SALT
        // 12 NONCE
        // 16 GCM TAG

        return Math.max(
            0,
            payloadBytes - 48
        );

    }


    if (method === "phase") {

        if (info.channels !== 1) {

            return 0;

        }


        const segmentSize =
            512;


        const segments =
            Math.floor(
                info.samples /
                segmentSize
            );


        const payloadBytes =
            segments * 2 - 4;


        return Math.max(
            0,
            payloadBytes - 48
        );

    }


    return 0;

}


/* =====================================================
   ASCII HELPER
===================================================== */

function readAscii(
    view,
    offset,
    length
) {

    let result = "";


    for (
        let i = 0;
        i < length;
        i++
    ) {

        result += String.fromCharCode(
            view.getUint8(
                offset + i
            )
        );

    }


    return result;

}


/* =====================================================
   HIDE FORM
===================================================== */

function initializeHideForm() {

    const form =
        document.getElementById(
            "hideForm"
        );


    if (!form) {
        return;
    }


    const method =
        document.getElementById(
            "hideMethod"
        );


    method.addEventListener(
        "change",
        () => {

            if (state.hideFile) {

                checkAudioCapacity(
                    state.hideFile
                );

            }

        }
    );


    form.addEventListener(
        "submit",
        async (event) => {

            event.preventDefault();


            if (!state.hideFile) {

                showToast(
                    "Please select a WAV file.",
                    "error"
                );

                return;

            }


            const message =
                document.getElementById(
                    "hideMessage"
                ).value;


            const password =
                document.getElementById(
                    "hidePassword"
                ).value;


            if (!message.trim()) {

                showToast(
                    "Please enter a secret message.",
                    "error"
                );

                return;

            }


            if (!password) {

                showToast(
                    "Please enter a password.",
                    "error"
                );

                return;

            }


            const formData =
                new FormData();


            formData.append(
                "audio",
                state.hideFile
            );


            formData.append(
                "message",
                message
            );


            formData.append(
                "password",
                password
            );


            formData.append(
                "method",
                method.value
            );


            const button =
                document.getElementById(
                    "hideSubmit"
                );


            const spinner =
                document.getElementById(
                    "hideSpinner"
                );


            setLoading(
                button,
                spinner,
                true
            );


            hideElement(
                document.getElementById(
                    "hideResult"
                )
            );


            try {

                const response =
                    await fetch(
                        "/api/hide",
                        {
                            method: "POST",
                            body: formData
                        }
                    );


                const data =
                    await parseJsonResponse(
                        response
                    );


                if (
                    !response.ok ||
                    !data.success
                ) {

                    throw new Error(
                        data.error ||
                        "Failed to hide message."
                    );

                }


                /* ----------------------------------
                   CREATE AUDIO DATA URL
                ---------------------------------- */

                const audioUrl =
                    "data:audio/wav;base64," +
                    data.audio_base64;


                /* ----------------------------------
                   AUDIO PLAYER
                ---------------------------------- */

                const player =
                    document.getElementById(
                        "hideAudioPlayer"
                    );


                player.pause();

                player.removeAttribute(
                    "src"
                );

                player.load();


                player.src =
                    audioUrl;

                player.load();


                /* ----------------------------------
                   DOWNLOAD BUTTON
                ---------------------------------- */

                const download =
                    document.getElementById(
                        "hideDownload"
                    );


                download.href =
                    audioUrl;


                download.download =
                    data.filename ||
                    "audio_stego.wav";


                /* ----------------------------------
                   SHOW RESULT
                ---------------------------------- */

                showElement(
                    document.getElementById(
                        "hideResult"
                    )
                );


                showToast(
                    "Stego WAV created successfully!",
                    "success"
                );


                /* ----------------------------------
                   Scroll to result
                ---------------------------------- */

                document
                    .getElementById(
                        "hideResult"
                    )
                    .scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });


            } catch (error) {

                console.error(
                    error
                );

                showToast(
                    error.message ||
                    "Could not connect to the server.",
                    "error"
                );

            } finally {

                setLoading(
                    button,
                    spinner,
                    false
                );

            }

        }
    );

}


/* =====================================================
   EXTRACT FORM
===================================================== */

function initializeExtractForm() {

    const form =
        document.getElementById(
            "extractForm"
        );


    if (!form) {
        return;
    }


    form.addEventListener(
        "submit",
        async (event) => {

            event.preventDefault();


            if (!state.extractFile) {

                showToast(
                    "Please select the stego WAV file.",
                    "error"
                );

                return;

            }


            const password =
                document.getElementById(
                    "extractPassword"
                ).value;


            const method =
                document.getElementById(
                    "extractMethod"
                ).value;


            if (!password) {

                showToast(
                    "Please enter the password.",
                    "error"
                );

                return;

            }


            const formData =
                new FormData();


            formData.append(
                "audio",
                state.extractFile
            );


            formData.append(
                "password",
                password
            );


            formData.append(
                "method",
                method
            );


            const button =
                document.getElementById(
                    "extractSubmit"
                );


            const spinner =
                document.getElementById(
                    "extractSpinner"
                );


            setLoading(
                button,
                spinner,
                true
            );


            hideElement(
                document.getElementById(
                    "extractResult"
                )
            );


            try {

                const response =
                    await fetch(
                        "/api/extract",
                        {
                            method: "POST",
                            body: formData
                        }
                    );


                const data =
                    await parseJsonResponse(
                        response
                    );


                if (
                    !response.ok ||
                    !data.success
                ) {

                    throw new Error(
                        data.error ||
                        "Could not extract the message."
                    );

                }


                const output =
                    document.getElementById(
                        "extractMessage"
                    );


                output.value =
                    data.extracted_message;


                showElement(
                    document.getElementById(
                        "extractResult"
                    )
                );


                showToast(
                    "Message extracted successfully!",
                    "success"
                );


                document
                    .getElementById(
                        "extractResult"
                    )
                    .scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });


            } catch (error) {

                console.error(
                    error
                );

                showToast(
                    error.message ||
                    "Could not connect to the server.",
                    "error"
                );

            } finally {

                setLoading(
                    button,
                    spinner,
                    false
                );

            }

        }
    );

}


/* =====================================================
   DETECT FORM
===================================================== */

function initializeDetectForm() {

    const form =
        document.getElementById(
            "detectForm"
        );


    if (!form) {
        return;
    }


    form.addEventListener(
        "submit",
        async (event) => {

            event.preventDefault();


            if (!state.detectFile) {

                showToast(
                    "Please select a WAV file.",
                    "error"
                );

                return;

            }


            const formData =
                new FormData();


            formData.append(
                "audio",
                state.detectFile
            );


            const button =
                document.getElementById(
                    "detectSubmit"
                );


            const spinner =
                document.getElementById(
                    "detectSpinner"
                );


            setLoading(
                button,
                spinner,
                true
            );


            hideElement(
                document.getElementById(
                    "detectResult"
                )
            );


            try {

                const response =
                    await fetch(
                        "/api/detect",
                        {
                            method: "POST",
                            body: formData
                        }
                    );


                const data =
                    await parseJsonResponse(
                        response
                    );


                if (
                    !response.ok ||
                    !data.success
                ) {

                    throw new Error(
                        data.error ||
                        "Detection failed."
                    );

                }


                /* ----------------------------------
                   RF
                ---------------------------------- */

                const rf =
                    data.random_forest;


                const rfProbability =
                    Math.round(
                        Number(
                            rf.stego_probability
                        ) * 100
                    );


                document.getElementById(
                    "rfProbability"
                ).textContent =
                    `${rfProbability}%`;


                document.getElementById(
                    "rfLabel"
                ).textContent =
                    rf.prediction;


                document.getElementById(
                    "rfBar"
                ).style.width =
                    `${rfProbability}%`;


                /* ----------------------------------
                   CNN
                ---------------------------------- */

                const cnn =
                    data.cnn;


                const cnnProbability =
                    Math.round(
                        Number(
                            cnn.stego_probability
                        ) * 100
                    );


                document.getElementById(
                    "cnnProbability"
                ).textContent =
                    `${cnnProbability}%`;


                document.getElementById(
                    "cnnLabel"
                ).textContent =
                    cnn.prediction;


                document.getElementById(
                    "cnnBar"
                ).style.width =
                    `${cnnProbability}%`;


                /* ----------------------------------
                   AGREEMENT
                ---------------------------------- */

                const agreement =
                    document.getElementById(
                        "agreementBadge"
                    );


                if (data.agreement) {

                    agreement.textContent =
                        "✓ Models Agree";

                } else {

                    agreement.textContent =
                        "⚠ Models Disagree";

                }


                /* ----------------------------------
                   SPECTROGRAM
                ---------------------------------- */

                const image =
                    document.getElementById(
                        "spectrogram"
                    );


                const imageUrl =
                    "data:image/png;base64," +
                    data.spectrogram;


                image.src =
                    imageUrl;


                /* ----------------------------------
                   SPECTROGRAM DOWNLOAD
                ---------------------------------- */

                const spectrogramDownload =
                    document.getElementById(
                        "spectrogramDownload"
                    );


                spectrogramDownload.href =
                    imageUrl;


                spectrogramDownload.download =
                    "spectrogram.png";


                /* ----------------------------------
                   SHOW RESULT
                ---------------------------------- */

                showElement(
                    document.getElementById(
                        "detectResult"
                    )
                );


                showToast(
                    "Audio analysis completed.",
                    "success"
                );


                document
                    .getElementById(
                        "detectResult"
                    )
                    .scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });


            } catch (error) {

                console.error(
                    error
                );

                showToast(
                    error.message ||
                    "Could not analyze the audio.",
                    "error"
                );

            } finally {

                setLoading(
                    button,
                    spinner,
                    false
                );

            }

        }
    );

}


/* =====================================================
   PASSWORD SHOW/HIDE
===================================================== */

function initializePasswordButtons() {

    const buttons =
        document.querySelectorAll(
            "[data-toggle-password]"
        );


    buttons.forEach(
        (button) => {

            button.addEventListener(
                "click",
                () => {

                    const targetId =
                        button.dataset
                            .togglePassword;


                    const input =
                        document.getElementById(
                            targetId
                        );


                    if (!input) {
                        return;
                    }


                    if (
                        input.type === "password"
                    ) {

                        input.type =
                            "text";

                        button.textContent =
                            "🙈";

                    } else {

                        input.type =
                            "password";

                        button.textContent =
                            "👁";

                    }

                }
            );

        }
    );

}


/* =====================================================
   MESSAGE COUNTER
===================================================== */

function initializeMessageCounter() {

    const message =
        document.getElementById(
            "hideMessage"
        );


    if (!message) {
        return;
    }


    message.addEventListener(
        "input",
        updateMessageCounter
    );


    updateMessageCounter();

}


function updateMessageCounter() {

    const message =
        document.getElementById(
            "hideMessage"
        );


    const counter =
        document.getElementById(
            "messageCounter"
        );


    if (
        !message ||
        !counter
    ) {

        return;

    }


    const bytes =
        new Blob(
            [message.value]
        ).size;


    if (state.hideCapacity > 0) {

        counter.textContent =
            `${bytes} / ${state.hideCapacity} bytes`;


        if (
            bytes >
            state.hideCapacity
        ) {

            counter.style.color =
                "#ff6b7a";

        } else {

            counter.style.color =
                "";

        }

    } else {

        counter.textContent =
            `${bytes} bytes`;

    }

}


/* =====================================================
   COPY EXTRACTED MESSAGE
===================================================== */

function initializeCopyButton() {

    const button =
        document.getElementById(
            "copyExtracted"
        );


    if (!button) {
        return;
    }


    button.addEventListener(
        "click",
        async () => {

            const text =
                document.getElementById(
                    "extractMessage"
                ).value;


            if (!text) {

                showToast(
                    "There is no message to copy.",
                    "error"
                );

                return;

            }


            try {

                await navigator.clipboard.writeText(
                    text
                );


                showToast(
                    "Message copied.",
                    "success"
                );


            } catch {

                const textarea =
                    document.getElementById(
                        "extractMessage"
                    );


                textarea.select();

                document.execCommand(
                    "copy"
                );


                showToast(
                    "Message copied.",
                    "success"
                );

            }

        }
    );

}


/* =====================================================
   API JSON PARSER
===================================================== */

async function parseJsonResponse(
    response
) {

    const text =
        await response.text();


    try {

        return JSON.parse(text);

    } catch {

        return {

            success: false,

            error:
                text ||
                `Server error (${response.status})`

        };

    }

}


/* =====================================================
   LOADING
===================================================== */

function setLoading(
    button,
    spinner,
    loading
) {

    if (!button) {
        return;
    }


    button.disabled =
        loading;


    if (spinner) {

        if (loading) {

            spinner.classList.remove(
                "hidden"
            );

        } else {

            spinner.classList.add(
                "hidden"
            );

        }

    }

}


/* =====================================================
   SHOW / HIDE
===================================================== */

function showElement(element) {

    if (element) {

        element.classList.remove(
            "hidden"
        );

    }

}


function hideElement(element) {

    if (element) {

        element.classList.add(
            "hidden"
        );

    }

}


/* =====================================================
   TOAST
===================================================== */

function showToast(
    message,
    type = "success"
) {

    const container =
        document.getElementById(
            "toastContainer"
        );


    if (!container) {
        return;
    }


    const toast =
        document.createElement(
            "div"
        );


    toast.className =
        `toast ${type}`;


    toast.textContent =
        message;


    container.appendChild(
        toast
    );


    setTimeout(
        () => {

            toast.style.opacity =
                "0";

            toast.style.transform =
                "translateY(10px)";


            setTimeout(
                () => {

                    toast.remove();

                },
                250
            );

        },
        3500
    );

}


/* =====================================================
   FORMAT BYTES
===================================================== */

function formatBytes(bytes) {

    if (
        !Number.isFinite(bytes) ||
        bytes <= 0
    ) {

        return "0 B";

    }


    const units = [
        "B",
        "KB",
        "MB",
        "GB"
    ];


    const index =
        Math.floor(
            Math.log(bytes) /
            Math.log(1024)
        );


    const safeIndex =
        Math.min(
            index,
            units.length - 1
        );


    return (
        bytes /
        Math.pow(
            1024,
            safeIndex
        )
    ).toFixed(
        safeIndex === 0 ? 0 : 2
    ) +
    " " +
    units[safeIndex];

}