// ======================================================
// AI Handwritten Digit Recognition
// script.js - Part 1
// Canvas & Drawing Functions
// ======================================================

// ------------------------------------------------------
// Canvas Setup
// ------------------------------------------------------

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let drawing = false;

// White Background
ctx.fillStyle = "white";
ctx.fillRect(0, 0, canvas.width, canvas.height);

// Brush Settings
ctx.strokeStyle = "black";
ctx.lineWidth = 18;
ctx.lineCap = "round";
ctx.lineJoin = "round";

// ------------------------------------------------------
// Helper Functions
// ------------------------------------------------------

function getMousePosition(event){

    const rect = canvas.getBoundingClientRect();

    return{

        x:event.clientX-rect.left,

        y:event.clientY-rect.top

    };

}

function getTouchPosition(event){

    const rect = canvas.getBoundingClientRect();

    return{

        x:event.touches[0].clientX-rect.left,

        y:event.touches[0].clientY-rect.top

    };

}

// ------------------------------------------------------
// Drawing Functions
// ------------------------------------------------------

function startDrawing(event){

    drawing=true;

    draw(event);

}

function stopDrawing(){

    drawing=false;

    ctx.beginPath();

}

function draw(event){

    if(!drawing) return;

    const position=getMousePosition(event);

    ctx.lineTo(

        position.x,

        position.y

    );

    ctx.stroke();

    ctx.beginPath();

    ctx.moveTo(

        position.x,

        position.y

    );

}

// ------------------------------------------------------
// Mouse Events
// ------------------------------------------------------

canvas.addEventListener(

    "mousedown",

    startDrawing

);

canvas.addEventListener(

    "mouseup",

    stopDrawing

);

canvas.addEventListener(

    "mouseleave",

    stopDrawing

);

canvas.addEventListener(

    "mousemove",

    draw

);

// ------------------------------------------------------
// Mobile Touch Support
// ------------------------------------------------------

canvas.addEventListener(

    "touchstart",

    function(event){

        event.preventDefault();

        drawing=true;

    }

);

canvas.addEventListener(

    "touchmove",

    function(event){

        event.preventDefault();

        if(!drawing) return;

        const position=getTouchPosition(event);

        ctx.lineTo(

            position.x,

            position.y

        );

        ctx.stroke();

        ctx.beginPath();

        ctx.moveTo(

            position.x,

            position.y

        );

    }

);

canvas.addEventListener(

    "touchend",

    function(){

        drawing=false;

        ctx.beginPath();

    }

);

// ------------------------------------------------------
// Status Message
// ------------------------------------------------------

function setStatus(message,color="#0f7d43"){

    const status=document.getElementById("status");

    if(status){

        status.innerText=message;

        status.style.color=color;

    }

}

// ------------------------------------------------------
// Loading State
// ------------------------------------------------------

function setLoading(isLoading){

    const button=document.getElementById("predictBtn");

    if(!button) return;

    if(isLoading){

        button.disabled=true;

        button.innerText="Analyzing...";

    }

    else{

        button.disabled=false;

        button.innerText="Predict Digit";

    }

}

// ------------------------------------------------------
// Clear Canvas
// ------------------------------------------------------

document

.getElementById("clearBtn")

.addEventListener("click",()=>{

    ctx.fillStyle="white";

    ctx.fillRect(

        0,

        0,

        canvas.width,

        canvas.height

    );

    document.getElementById("prediction").innerText="-";

    document.getElementById("confidence").innerText="0%";

    document.getElementById("progressBar").style.width="0%";

    const processing=document.getElementById("processingTime");

    if(processing){

        processing.innerText="-";

    }

    document.getElementById("topPredictions").innerHTML=

    `

    <tr>

        <td>-</td>

        <td>-</td>

    </tr>

    `;

    setStatus("Canvas Cleared");

});

// ------------------------------------------------------
// Upload Image
// ------------------------------------------------------

document

.getElementById("uploadImage")

.addEventListener("change",function(event){

    const file=event.target.files[0];

    if(!file) return;

    const img=new Image();

    img.onload=function(){

        ctx.fillStyle="white";

        ctx.fillRect(

            0,

            0,

            canvas.width,

            canvas.height

        );

        ctx.drawImage(

            img,

            0,

            0,

            canvas.width,

            canvas.height

        );

        setStatus("Image Uploaded Successfully");

    };

    img.src=URL.createObjectURL(file);

});

// ======================================================
// script.js - Part 2
// Prediction & Dashboard
// ======================================================

// ------------------------------------------------------
// Predict Button
// ------------------------------------------------------

document

.getElementById("predictBtn")

.addEventListener("click", async ()=>{

    try{

        setLoading(true);

        setStatus("Analyzing your digit...");

        const image = canvas.toDataURL("image/png");

        const response = await fetch("/predict",{

            method:"POST",

            headers:{
                "Content-Type":"application/json"
            },

            body:JSON.stringify({

                image:image

            })

        });

        const data = await response.json();

        setLoading(false);

        // ------------------------------------------
        // Error
        // ------------------------------------------

        if(data.status==="error"){

            setStatus(data.message,"red");

            return;

        }

        // ------------------------------------------
        // Blank Canvas
        // ------------------------------------------

        if(data.status==="blank"){

            setStatus("Please draw a digit first.","orange");

            return;

        }

        // ------------------------------------------
        // Prediction
        // ------------------------------------------

        document.getElementById("prediction").innerText =
        data.prediction;

        document.getElementById("confidence").innerText =
        data.confidence + "%";

        document.getElementById("progressBar").style.width =
        data.confidence + "%";

        // ------------------------------------------
        // Processing Time
        // ------------------------------------------

        const processing =
        document.getElementById("processingTime");

        if(processing){

            processing.innerText =
            data.processing_time + " sec";

        }

        // ------------------------------------------
        // Top 3 Predictions
        // ------------------------------------------

        let html="";

        data.top3.forEach(item=>{

            html += `

            <tr>

                <td>${item.digit}</td>

                <td>${item.probability}%</td>

            </tr>

            `;

        });

        document.getElementById("topPredictions").innerHTML =
        html;

        // ------------------------------------------
        // Confidence Message
        // ------------------------------------------

        if(data.status==="uncertain"){

            setStatus(

                "⚠ " + data.message,

                "orange"

            );

        }

        else{

            setStatus(

                "Prediction Complete ✓",

                "#0f7d43"

            );

        }

    }

    catch(error){

        setLoading(false);

        console.error(error);

        setStatus(

            "Server Error.",

            "red"

        );

    }

});

// ------------------------------------------------------
// Load Model Metrics
// ------------------------------------------------------

window.addEventListener("load", async ()=>{

    try{

        const response = await fetch(

            "/static/model_metrics.json"

        );

        const metrics = await response.json();

        if(document.getElementById("accuracy")){

            document.getElementById("accuracy").innerText =

            metrics.accuracy + "%";

        }

        if(document.getElementById("loss")){

            document.getElementById("loss").innerText =

            metrics.loss;

        }

        if(document.getElementById("epochs")){

            document.getElementById("epochs").innerText =

            metrics.epochs_completed;

        }

        if(document.getElementById("dataset")){

            document.getElementById("dataset").innerText =

            metrics.dataset;

        }

        if(document.getElementById("modelName")){

            document.getElementById("modelName").innerText =

            metrics.model;

        }

    }

    catch(error){

        console.log(

            "Unable to load model metrics."

        );

    }

});

