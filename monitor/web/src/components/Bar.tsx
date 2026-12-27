import mark from "../../../../brand/mark.svg";

const MONITOR = "https://github.com/narasim-teja/makes-sense/tree/main/monitor";
const link = "inline-flex min-h-11 items-center font-[540] text-ink underline-offset-4 hover:underline";

export function Bar() {
  return (
    <nav
      aria-label="Project"
      className="relative row-start-1 flex hero:hidden items-center gap-6 text-sm whitespace-nowrap text-soft max-[24rem]:gap-3 max-[24rem]:text-[0.8125rem]"
    >
      <p className="mr-auto flex items-center gap-2">
        <img src={mark} alt="" width={28} height={28} className="-ml-1" />
        <b className="font-[680] tracking-[0.01em] text-ink [font-stretch:112%]">makes-sense</b>
        <span className="ml-2 max-md:hidden">a smol world model that lives in a monitor</span>
      </p>
      <a className={link} href={MONITOR} target="_blank" rel="noopener">
        How it works
      </a>
      <a className={link} href={`${MONITOR}/web`} target="_blank" rel="noopener">
        Source
      </a>
    </nav>
  );
}
