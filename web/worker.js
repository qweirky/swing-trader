import html from './index.html';
import icon from './icon.svg';
export default {async fetch(request, env) {
 const headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'};
 if (!env.APP_PASSWORD || request.headers.get('Authorization') !== 'Basic '+btoa('trader:'+env.APP_PASSWORD)) return new Response('Sign in',{status:401,headers:{...headers,'WWW-Authenticate':'Basic realm="Swing Trader"'}});
 const path=new URL(request.url).pathname;
 if(path==='/api/state') return new Response(await env.DATA.get('state') || '{}',{headers:{...headers,'Content-Type':'application/json'}});
 if(path==='/icon.svg') return new Response(icon,{headers:{...headers,'Content-Type':'image/svg+xml'}});
 if(path==='/manifest.json') return Response.json({name:'Swing Trader',short_name:'Swing',start_url:'/',display:'standalone',icons:[{src:'/icon.svg',sizes:'any',type:'image/svg+xml'}],background_color:'#111827',theme_color:'#111827'},{headers});
 return new Response(html,{headers:{...headers,'Content-Type':'text/html; charset=utf-8'}});
}};
