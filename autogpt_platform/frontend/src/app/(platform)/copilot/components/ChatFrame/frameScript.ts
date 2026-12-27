import { Key } from "@/services/storage/local-storage";
import {
  FRAME_LOADING_TEXT,
  FRAME_PENDING_TEXT,
  SEND_PENDING_ATTRIBUTE,
} from "./chatFrameHandoff";

// Before React, Enter or send marks the message pending instead of losing the
// key, and emptying the box drops that send. The first lines keep room for the
// notification banner by `isBannerVisible`'s rule, which only the browser can
// answer. Plain ES5 because it runs uncompiled from the server's HTML.
export const FRAME_HYDRATED_ATTRIBUTE = "data-hydrated";
export const FRAME_COMPOSING_ATTRIBUTE = "data-composing";
export const FRAME_BANNER_ROOM_ATTRIBUTE = "data-banner-room";

export const FRAME_SCRIPT = `(function(){
var s=document.currentScript,r=s&&s.parentElement;if(!r)return;
function g(k){try{return localStorage.getItem(k)}catch(_){return null}}
var n=window.Notification&&Notification.permission,o=g("${Key.COPILOT_NOTIFICATIONS_ENABLED}");
if((n==="default"||n==="granted")&&g("${Key.COPILOT_NOTIFICATION_BANNER_DISMISSED}")!=="true"&&o!=="false"&&!(o==="true"&&n==="granted"))r.setAttribute("${FRAME_BANNER_ROOM_ATTRIBUTE}","");
var i=r.querySelector("textarea"),b=r.querySelector("[data-frame-send]");if(!i)return;
function m(x){var t=r.querySelector('[role="status"]');if(t)t.textContent=x}
function q(){if(r.hasAttribute("${FRAME_HYDRATED_ATTRIBUTE}")||!i.value.trim())return;
r.setAttribute("${SEND_PENDING_ATTRIBUTE}","");m(${JSON.stringify(FRAME_PENDING_TEXT)})}
i.addEventListener("input",function(){
if(i.value.trim()||!r.hasAttribute("${SEND_PENDING_ATTRIBUTE}")||r.hasAttribute("${FRAME_HYDRATED_ATTRIBUTE}"))return;
r.removeAttribute("${SEND_PENDING_ATTRIBUTE}");m(${JSON.stringify(FRAME_LOADING_TEXT)})});
i.addEventListener("keydown",function(e){
if(e.key!=="Enter"||e.shiftKey||e.isComposing||e.keyCode===229||r.hasAttribute("${FRAME_HYDRATED_ATTRIBUTE}"))return;
if(window.matchMedia&&matchMedia("(pointer: coarse)").matches)return;
e.preventDefault();q()});
i.addEventListener("compositionstart",function(){r.setAttribute("${FRAME_COMPOSING_ATTRIBUTE}","")});
i.addEventListener("compositionend",function(){r.removeAttribute("${FRAME_COMPOSING_ATTRIBUTE}")});
if(b)b.addEventListener("click",q)})();`;
