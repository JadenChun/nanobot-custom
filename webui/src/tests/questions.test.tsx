import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { SessionQuestionCard } from '@/components/thread/SessionQuestionCard'
import { SessionQuestions } from '@/components/thread/SessionQuestions'

const request = (questions: Array<{
  prompt: string
  options?: Array<{ label: string; description?: string; recommended?: boolean }>
  multiple?: boolean
  allow_custom?: boolean
}>) => ({
  request_id: 'request-1',
  session_key: 'session-1',
  questions,
})

describe('SessionQuestionCard', () => {
  it('renders grouped single-choice questions and submits their option labels in question order', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn().mockResolvedValue(undefined)

    render(
      <SessionQuestionCard
        request={request([
          {
            prompt: 'Choose a style',
            options: [
              { label: 'Concise', description: 'Use fewer words', recommended: true },
              { label: 'Detailed', description: 'Include more context' },
            ],
          },
          {
            prompt: 'Choose a tone',
            options: [{ label: 'Warm' }, { label: 'Formal' }],
          },
        ])}
        onReply={onReply}
      />,
    )

    expect(screen.getByText('Choose a style')).toBeTruthy()
    expect(screen.getByText('Choose a tone')).toBeTruthy()
    expect(screen.getByRole('radio', { name: /Concise/ })).toBeTruthy()
    expect(screen.getByText('Use fewer words')).toBeTruthy()
    expect(screen.getByText('Recommended')).toBeTruthy()

    await user.click(screen.getByRole('button', { name: /submit/i }))
    expect(onReply).not.toHaveBeenCalled()

    await user.click(screen.getByRole('radio', { name: /Concise/ }))
    await user.click(screen.getByRole('radio', { name: /Warm/ }))
    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledWith([['Concise'], ['Warm']]))
  })

  it('renders multiple-choice questions as checkboxes and submits selected option labels', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn().mockResolvedValue(undefined)

    render(
      <SessionQuestionCard
        request={request([
          {
            prompt: 'Select topics',
            multiple: true,
            options: [{ label: 'Planning' }, { label: 'Coding' }, { label: 'Writing' }],
          },
        ])}
        onReply={onReply}
      />,
    )

    const planning = screen.getByRole('checkbox', { name: /Planning/ })
    const coding = screen.getByRole('checkbox', { name: /Coding/ })
    expect(screen.getByRole('checkbox', { name: /Writing/ })).toBeTruthy()

    await user.click(planning)
    await user.click(coding)
    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledWith([['Planning', 'Coding']]))
  })

  it('provides text input for questions without options and for questions that allow custom input', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn().mockResolvedValue(undefined)

    render(
      <SessionQuestionCard
        request={request([
          { prompt: 'What should we call it?' },
          {
            prompt: 'Select a topic or add one',
            allow_custom: true,
            options: [{ label: 'Planning' }],
          },
        ])}
        onReply={onReply}
      />
    )

    const textInputs = screen.getAllByRole('textbox')
    expect(textInputs).toHaveLength(2)
    const nameInput = textInputs[0]
    await user.type(nameInput, 'Project Aurora')
    await user.click(screen.getByRole('radio', { name: /Planning/ }))
    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledWith([['Project Aurora'], ['Planning']]))
  })

  it('sends null on Cancel', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn().mockResolvedValue(undefined)

    render(
      <SessionQuestionCard
        request={request([{ prompt: 'Choose a style', options: [{ label: 'Concise' }] }])}
        onReply={onReply}
      />,
    )

    await user.click(screen.getByRole('button', { name: /cancel/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledWith(null))
  })

  it('keeps selections after a failed reply so the user can retry', async () => {
    const user = userEvent.setup()
    const onReply = vi.fn()
      .mockRejectedValueOnce(new Error('Temporary failure'))
      .mockResolvedValueOnce(undefined)

    render(
      <SessionQuestionCard
        request={request([{ prompt: 'Choose a style', options: [{ label: 'Concise' }] }])}
        onReply={onReply}
      />,
    )

    const concise = screen.getByRole('radio', { name: /Concise/ })
    await user.click(concise)
    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledTimes(1))
    expect((concise as HTMLInputElement).checked).toBe(true)

    await user.click(screen.getByRole('button', { name: /submit/i }))

    await waitFor(() => expect(onReply).toHaveBeenCalledTimes(2))
    expect(onReply).toHaveBeenNthCalledWith(1, [['Concise']])
    expect(onReply).toHaveBeenNthCalledWith(2, [['Concise']])
  })
})

describe('SessionQuestions placement variants', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('renders dock variant as a composer-dock card scoped to the active session', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      items: [
        request([{ prompt: 'Active chat question', options: [{ label: 'Yes' }] }]),
        {
          request_id: 'request-2',
          session_key: 'session-2',
          questions: [{ prompt: 'Other chat question', options: [{ label: 'No' }] }],
        },
      ],
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })))

    const transport = { requestMutation: vi.fn().mockResolvedValue({}) }
    render(
      <SessionQuestions
        variant="dock"
        transport={transport}
        getToken={() => 'tok'}
        sessionKey="session-1"
        titleFor={(key) => `Title ${key}`}
        connected
      />,
    )

    await waitFor(() => expect(screen.getByTestId('session-questions-dock')).toBeTruthy())
    expect(screen.queryByTestId('session-questions-banner')).toBeNull()
    expect(screen.getByText('Active chat question')).toBeTruthy()
    expect(screen.queryByText('Other chat question')).toBeNull()
  })

  it('renders banner variant for cross-session overview', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      items: [
        request([{ prompt: 'First question', options: [{ label: 'Yes' }] }]),
        {
          request_id: 'request-2',
          session_key: 'session-2',
          questions: [{ prompt: 'Second question', options: [{ label: 'No' }] }],
        },
      ],
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })))

    const transport = { requestMutation: vi.fn().mockResolvedValue({}) }
    render(
      <SessionQuestions
        variant="banner"
        transport={transport}
        getToken={() => 'tok'}
        sessionKey={null}
        titleFor={(key) => `Title ${key}`}
        connected
      />,
    )

    await waitFor(() => expect(screen.getByTestId('session-questions-banner')).toBeTruthy())
    expect(screen.queryByTestId('session-questions-dock')).toBeNull()
    expect(screen.getByTestId('session-questions-banner').className).toContain('pointer-events-none')
    expect(screen.getByTestId('session-questions-banner').className).toContain('absolute')
    expect(screen.getByText('First question')).toBeTruthy()
    expect(screen.getByText('Second question')).toBeTruthy()
  })

  it.each(['nanobot-native-resume', 'online', 'pageshow'])(
    'retries and clears the error banner on %s',
    async (eventName) => {
      const fetchMock = vi.fn()
        .mockRejectedValueOnce(new Error('network'))
        .mockResolvedValueOnce(new Response(JSON.stringify({ items: [] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }))
      vi.stubGlobal('fetch', fetchMock)

      const transport = { requestMutation: vi.fn().mockResolvedValue({}) }
      render(
        <SessionQuestions
          variant="dock"
          transport={transport}
          getToken={() => 'tok'}
          sessionKey="session-1"
          titleFor={(key) => `Title ${key}`}
          connected
        />,
      )

      await waitFor(() => expect(screen.getByRole('button', { name: /Could not load questions\. Retry/i })).toBeTruthy())

      fireEvent(window, new Event(eventName))

      await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2))
      await waitFor(() => expect(screen.queryByRole('button', { name: /Could not load questions\. Retry/i })).toBeNull())
    },
  )

  it('clears a stale error banner when disconnected and re-fetches on reconnect', async () => {
    const fetchMock = vi.fn()
      .mockRejectedValueOnce(new Error('network'))
      .mockResolvedValueOnce(new Response(JSON.stringify({
        items: [request([{ prompt: 'Recovered question', options: [{ label: 'Yes' }] }])],
      }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }))
    vi.stubGlobal('fetch', fetchMock)

    const transport = { requestMutation: vi.fn().mockResolvedValue({}) }
    const { rerender } = render(
      <SessionQuestions
        variant="dock"
        transport={transport}
        getToken={() => 'tok'}
        sessionKey="session-1"
        titleFor={(key) => `Title ${key}`}
        connected
      />,
    )

    await waitFor(() => expect(screen.getByRole('button', { name: /Could not load questions\. Retry/i })).toBeTruthy())

    rerender(
      <SessionQuestions
        variant="dock"
        transport={transport}
        getToken={() => 'tok'}
        sessionKey="session-1"
        titleFor={(key) => `Title ${key}`}
        connected={false}
      />,
    )

    await waitFor(() => expect(screen.queryByRole('button', { name: /Could not load questions\. Retry/i })).toBeNull())

    rerender(
      <SessionQuestions
        variant="dock"
        transport={transport}
        getToken={() => 'tok'}
        sessionKey="session-1"
        titleFor={(key) => `Title ${key}`}
        connected
      />,
    )

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.getByText('Recovered question')).toBeTruthy())
    expect(screen.queryByRole('button', { name: /Could not load questions\. Retry/i })).toBeNull()
  })
})
