const video=document.getElementById("video");

const canvas=document.getElementById("overlay");

const ctx=canvas.getContext("2d");

const prediction=document.getElementById("prediction");

const confidence=document.getElementById("confidence");

const sentence=document.getElementById("sentence");

let currentPrediction="-";

navigator.mediaDevices.getUserMedia(
{
	video:true
}
)
.then(
	stream=>
{
	video.srcObject=stream;
}
);

const hands=new Hands(
{
	locateFile:(file)=>
	{
		return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
	}
}
);

hands.setOptions(
{
	maxNumHands:1,
	modelComplexity:1,
	minDetectionConfidence:0.7,
	minTrackingConfidence:0.7
}
);

hands.onResults(
	onResults
);

function onResults(results)
{
	canvas.width=video.clientWidth;

	canvas.height=video.clientHeight;

	ctx.clearRect(
		0,
		0,
		canvas.width,
		canvas.height
	);

	if(results.multiHandLandmarks)
	{
		for(const landmarks of results.multiHandLandmarks)
		{
			drawConnectors(
				ctx,
				landmarks,
				HAND_CONNECTIONS,
				{
					color:"#00FF00",
					lineWidth:4
				}
			);

			drawLandmarks(
				ctx,
				landmarks,
				{
					color:"#FFFFFF",
					lineWidth:2,
					radius:4
				}
			);
		}
	}
}

const camera=new Camera(
	video,
	{
		onFrame:async()=>
		{
			await hands.send(
			{
				image:video
			});

			sendForPrediction();
		},
		width:640,
		height:480
	}
);

camera.start();

const captureCanvas=document.createElement("canvas");

const captureContext=captureCanvas.getContext("2d");

async function sendForPrediction()
{
	if(video.videoWidth===0)
	{
		return;
	}

	captureCanvas.width=video.videoWidth;

	captureCanvas.height=video.videoHeight;

	captureContext.drawImage(
		video,
		0,
		0
	);

	const image=
		captureCanvas.toDataURL(
			"image/jpeg"
		);

	try
	{
		const response=
		await fetch(
			"/predict",
			{
				method:"POST",
				headers:
				{
					"Content-Type":"application/json"
				},
				body:JSON.stringify(
				{
					image:image
				})
			}
		);

		const result=
			await response.json();

		currentPrediction=result.label;

		prediction.innerText=result.label;

		confidence.innerText=
			"Confidence : "+
			result.confidence+
			"%";
	}
	catch(error)
	{
		console.log(error);
	}
}

document.getElementById(
	"addBtn"
).onclick=function()
{
	if(
		currentPrediction!=="-" &&
		parseFloat(
			confidence.innerText.replace(
				"Confidence : ",
				""
			).replace(
				"%",""
			)
		)>=50
	)
	{
		sentence.value+=currentPrediction;

		window.speechSynthesis.cancel();

		const speech=
			new SpeechSynthesisUtterance(
				sentence.value
			);

		speech.rate=1;

		window.speechSynthesis.speak(
			speech
		);
	}
};

document.getElementById(
	"spaceBtn"
).onclick=function()
{
	sentence.value+=" ";

	window.speechSynthesis.cancel();

	const speech=
		new SpeechSynthesisUtterance(
			"Space Added"
		);

	window.speechSynthesis.speak(
		speech
	);
};

document.getElementById(
	"backspaceBtn"
).onclick=function()
{
	if(sentence.value.length>0)
	{
		sentence.value=
			sentence.value.slice(
				0,
				-1
			);

		window.speechSynthesis.cancel();

		const speech=
			new SpeechSynthesisUtterance(
				"Deleted"
			);

		window.speechSynthesis.speak(
			speech
		);
	}
};

document.getElementById(
	"clearBtn"
).onclick=function()
{
	sentence.value="";
};

document.getElementById(
	"speakBtn"
).onclick=function()
{
	if(sentence.value.trim()!=="")
	{
		window.speechSynthesis.cancel();

		const speech=
			new SpeechSynthesisUtterance(
				sentence.value
			);

		speech.rate=1;

		window.speechSynthesis.speak(
			speech
		);
	}
};

document.addEventListener(
	"keydown",
	function(event)
	{
		if(event.code==="Space")
		{
			event.preventDefault();

			sentence.value+=" ";
		}

		if(event.code==="Backspace")
		{
			sentence.value=
				sentence.value.slice(
					0,
					-1
				);
		}

		if(event.code==="Enter")
		{
			if(sentence.value.trim()!=="")
			{
				window.speechSynthesis.cancel();

				const speech=
					new SpeechSynthesisUtterance(
						sentence.value
					);

				window.speechSynthesis.speak(
					speech
				);
			}
		}
	}
);